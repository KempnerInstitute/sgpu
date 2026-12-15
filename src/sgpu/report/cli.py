import argparse
import sys

from sgpu import _cliutil
from sgpu.scope.errors import ScopeError

from . import settings

_PROG = "sgpu report"

MODES = ("running", "finished")

DEFAULT_DATA = "full"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=_PROG,
        description="one self-contained HTML page: the averaged numbers and the series",
        epilog="examples:\n"
               "  sgpu report -j 12345                            writes 12345.html\n"
               "  sgpu report -j 12345 --all-metrics -o run.html\n"
               "  sgpu report -j 12345 -o - | gzip > run.html.gz  the page on stdout\n"
               "  sgpu report -j 12345 --ts 30m:90m -o slice.html\n"
               "  sgpu report finished -p gpu -D 1 --data averaged --show table\n"
               "  sgpu report -j 12345 --data series --show plot --all-metrics\n"
               "  sgpu report -j 12345 --no-grid                  the focused panel alone\n"
               "\nthree axes, independent:\n"
               "  --data   averaged | series | full   (series and full draw ONE job)\n"
               "  --show   table | plot | both        (default both)\n"
               "  --grid / --no-grid                  the whole-job panels (default: on)\n"
               "  --all-metrics                       the full catalog, not the summary set\n",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", nargs="?", choices=MODES, default=None,
                        help="running (default) or finished; a job id finds either")
    _add_selection(parser)
    parser.add_argument("--data", default=None, metavar="WHICH",
                        help="averaged | series | full (default: full for one named job, "
                             "averaged otherwise; a series covers one job)")
    parser.add_argument("--show", default="both", metavar="HOW",
                        help="table | plot | both (default: both)")
    parser.add_argument("--grid", action=argparse.BooleanOptionalAction, default=True,
                        help="the whole-job grid below the selectable panel: every GPU's "
                             "metrics overlaid, then one panel per metric (default: on; "
                             "--no-grid leaves the focused panel alone, and a much smaller "
                             "page)")
    parser.add_argument("--ts", default=None, metavar="SLICE",
                        help="how much of each run to draw. A bare duration is the LAST N, as "
                             "in sgpu scope ('90m'); a colon gives offsets from the run's "
                             "start ('30m:90m', ':90m', '30m:'). Default: every sample")
    parser.add_argument("--step", type=int, default=None, metavar="SECONDS",
                        help="sample the series at this step, 0 or more (default and 0: "
                             "the scrape interval, widened on a long job to stay under "
                             "Prometheus' point cap)")
    parser.add_argument("-o", "--out", default=None, metavar="FILE",
                        help="write the page here; '-' for stdout (default: named after the "
                             "selection; <jobid>.html for one job)")
    parser.add_argument("--title", default=None, metavar="TEXT",
                        help="the page's heading (default: describes the selection)")
    parser.add_argument("--timeout", type=float, default=None, metavar="SECONDS",
                        help="how long one squeue, sacct or Prometheus request may take "
                             "(default: [defaults] timeout). 0 removes the limit on the "
                             "Slurm commands only; Prometheus requests then keep [defaults] "
                             "timeout, or 60 when that is 0 too")
    parser.add_argument("--workers", type=int, default=8, metavar="N",
                        help="concurrent query sets (default: 8)")
    return parser


def _add_selection(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-j", "--jobid", action="append", default=[], metavar="ID",
                        help="report these job ids (repeatable)")
    parser.add_argument("-u", "--user", default=None, help="only this user's jobs")
    parser.add_argument("-A", "--account", default=None, help="only this account's jobs")
    parser.add_argument("-p", "--partition", default=None, help="only this partition")
    parser.add_argument("-a", "--all-users", action="store_true", default=None,
                        help="every user, not just yours")
    parser.add_argument("-D", "--days", type=int, default=None, metavar="N",
                        help="finished: jobs in the last N days, N 1 or more")
    parser.add_argument("-N", "--lastn", type=int, default=None, metavar="N",
                        help="finished: the most recent N jobs, N 1 or more")
    parser.add_argument("-S", "--starttime", default=None, metavar="TIME",
                        help="finished: window start, e.g. 2026-09-01")
    parser.add_argument("-E", "--endtime", default=None, metavar="TIME",
                        help="finished: window end")
    parser.add_argument("-t", "--state", default=None, metavar="LIST",
                        help="finished: which endings to include: completed, failed, timeout, "
                             "canceled or all, or several of the first four separated by "
                             "commas, such as failed,timeout (default: [defaults] state of "
                             "scope.toml, which is completed unless set)")
    parser.add_argument("--min-elapsed", default=None, metavar="DUR",
                        help="only runs longer than this: a whole number and a unit (s, m, h "
                             "or d), such as 30s, 5m or 2h; 0s keeps every run (default: 30m; "
                             "[defaults] min_elapsed of scope.toml does not apply here). Job "
                             "ids named with -j are exempt")
    parser.add_argument("--all-metrics", action="store_true",
                        help="the full metric catalog rather than the summary set")
    parser.add_argument("--no-store", action="store_true",
                        help="measure online, never from the local archive")
    parser.add_argument("--requery-empty", action="store_true",
                        help="ask the endpoint again about runs the archive says have no "
                             "samples")


def _resolve_data(args, jobids) -> tuple:
    single = len(jobids) == 1
    if args.data is None:
        if single:
            return DEFAULT_DATA, ""
        return "averaged", (
            "--data %s draws one job's series and this selection does not name one job, so "
            "the page carries the averaged half only. Name a job with -j for the series."
            % DEFAULT_DATA)
    if args.data in settings.SERIES_DATA and not single:
        raise ScopeError(
            "--data %s draws one job's series, and this selection names %s.\n"
            "Name one job with -j, or use --data averaged for the whole selection."
            % (args.data, "%d job ids" % len(jobids) if jobids else "no job id"))
    return args.data, ""


def _selection(args) -> tuple:
    window = (args.days, args.lastn, args.starttime, args.endtime, args.state)
    mode = args.mode or ("finished" if any(f is not None for f in window) else "running")

    user = args.user
    if not user and not args.all_users and not args.jobid:
        from sgpu.scope.slurm import default_user
        user = default_user()
        if not user:
            raise ScopeError(
                "could not determine the current user from $USER; pass -u/--user, or "
                "--all-users to report on everybody's jobs")
    data, note = _resolve_data(args, tuple(args.jobid or ()))
    return settings.Selection(
        mode=mode,
        explicit_mode=bool(args.mode),
        jobids=tuple(args.jobid or ()),
        user=user, all_users=args.all_users, account=args.account,
        partition=args.partition, days=args.days, lastn=args.lastn,
        starttime=args.starttime, endtime=args.endtime, state=args.state,
        min_elapsed=args.min_elapsed, no_store=args.no_store,
        requery_empty=args.requery_empty,
        data=data, show=args.show, all_metrics=args.all_metrics,
        ts=args.ts, step=args.step, out=_out(args, user, mode), title=args.title,
        grid=args.grid,
        timeout=args.timeout, workers=args.workers).validate(), note


def _out(args, user: str | None, mode: str) -> str | None:
    if args.out == "-":
        return None
    if args.out:
        return args.out
    if args.jobid:
        return "%s.html" % "_".join(args.jobid)
    return "%s.html" % "_".join(p for p in (args.partition, user, mode) if p)


def _title(selection: settings.Selection) -> str:
    if selection.title:
        return selection.title
    if selection.jobids:
        return "sgpu report: %s" % ", ".join(selection.jobids)
    parts = [p for p in (selection.partition, selection.user, selection.mode) if p]
    return "sgpu report: %s" % " ".join(parts)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = _parser().parse_args(argv)
    try:
        selection, note = _selection(args)
        if note:
            print("%s: note: %s" % (_PROG, note), file=sys.stderr)
        from . import collect, figures, page

        if (selection.data in settings.SERIES_DATA and selection.show != "table"
                and not figures.available()):
            raise settings.MissingBokeh(figures.missing())
        problem = _cliutil.unwritable_file(selection.out) if selection.out else ""
        if problem:
            raise ScopeError("cannot write the page to %s: %s. Nothing was measured; name "
                             "another file with -o, or '-o -' for stdout"
                             % (selection.out, problem))

        print("%s: measuring %s ..."
              % (_PROG, ", ".join(selection.jobids) or selection.mode), file=sys.stderr)
        measurement = collect.measure(selection)

        panel_note = ""
        if selection.data in settings.SERIES_DATA and measurement.series:
            drawn = sorted({one.jobid for one in measurement.series})
            if len(drawn) > 1:
                keep = drawn[0]
                measurement = measurement._replace(
                    series=[s for s in measurement.series if s.jobid == keep])
                panel_note = ("Series panels cover job %s alone, of the %d this selection "
                              "turned out to hold: one job id can name a whole array. Name a "
                              "task (12345_7) to choose which." % (keep, len(drawn)))
                print("%s: note: %s" % (_PROG, panel_note), file=sys.stderr)
        html = page.build(measurement, selection.data, selection.show,
                          _title(selection), panel_note=panel_note, grid=selection.grid)
        if selection.out:
            try:
                with open(selection.out, "w", encoding="utf-8") as handle:
                    handle.write(html)
            except OSError as exc:
                raise ScopeError("cannot write the page to %s: %s"
                                 % (selection.out, exc.strerror or exc)) from exc
            print("%s: wrote %s (%.1f MB)"
                  % (_PROG, selection.out, len(html) / 1048576.0), file=sys.stderr)
        else:
            sys.stdout.write(html)
        return 0
    except settings.MissingBokeh as exc:
        print("%s: %s" % (_PROG, exc), file=sys.stderr)
        return 2
    except ScopeError as exc:
        print("%s: error: %s" % (_PROG, exc), file=sys.stderr)
        return 2
