import csv
import sys

from sgpu import _cliutil
from sgpu.view import settings
from sgpu.view import tree as jtree


def _outline(built: "jtree.Tree", out=None, limit: int = 3, asked: str = "",
             failed=None) -> None:
    """The tree as text. ``failed`` gives, by job and header, why a query failed, which is
    printed under the job: its blank readings are unknown, not absent."""
    out = out or sys.stdout
    if built.is_empty:
        print("(nothing matched %s)" % (asked or "this selection"), file=out)
        return

    for user in built.users:
        print("%s  (%d jobs, %d samples)" % (user.user, len(user.jobs), user.sample_count),
              file=out)
        for job in user.jobs:
            print("  %s  (%d nodes, %d GPUs)" % (job.jobid, len(job.hosts), job.gpu_count),
                  file=out)
            for why in (failed or {}).get(job.jobid, {}).values():
                print("    unknown, not absent: %s" % why, file=out)
            for host in job.hosts:
                print("    %s  (%d GPUs, %d host rows)"
                      % (host.node, len(host.gpus), len(host.host_samples)), file=out)
                for gpu in host.gpus:
                    means = ", ".join(
                        "%s=%s" % (m, jtree.format_value(gpu.mean(m)))
                        for m in built.metrics[:4])
                    print("      %s  (%d samples)  %s"
                          % (gpu.label, gpu.sample_count, means), file=out)
                    for sample in gpu.gpu_samples[:limit]:
                        print("        %s" % sample.label, file=out)
                    if gpu.sample_count > limit:
                        print("        ... %d more samples"
                              % (gpu.sample_count - limit), file=out)


def _fetch_only(args: "settings.ShowArgs") -> list[str]:
    """Each mode or option given, whatever its value, that only chooses what to fetch."""
    named = ["the %s command" % args.mode] if args.mode else []
    return named + [name for value, name in (
        (args.jobid, "-j/--jobid"), (args.user, "-u/--user"),
        (args.account, "-A/--account"), (args.partition, "-p/--partition"),
        (args.all_users, "--all-users"), (args.finished, "--finished"),
        (args.days, "-D/--days"), (args.lastn, "-N/--lastn"),
        (args.starttime, "-S/--starttime"), (args.endtime, "-E/--endtime"),
        (args.state, "-t/--state"), (args.min_elapsed, "--min-elapsed"),
        (args.window, "--window"), (args.step, "--step"),
        (args.all_metrics, "--all-metrics"), (args.config, "-c/--config"))
        if value is not None and value != ()]


def _ignored_with_jobids(args: "settings.ShowArgs") -> list[str]:
    """Each selection flag given that named job ids override, as ``sgpu scope`` lists them."""
    if not args.jobid:
        return []
    return [name for value, name in (
        (args.days, "-D/--days"), (args.lastn, "-N/--lastn"),
        (args.starttime, "-S/--starttime"), (args.endtime, "-E/--endtime"),
        (args.partition, "-p/--partition"), (args.user, "-u/--user"),
        (args.all_users, "--all-users"), (args.account, "-A/--account"),
        (args.state, "-t/--state"), (args.min_elapsed, "--min-elapsed"))
        if value is not None]


def run(args: "settings.ShowArgs") -> int:
    refetch = None
    selection = None

    if args.from_file:
        inert = _fetch_only(args)
        if inert:
            print("sgpu view: %s cannot apply to --from: the file was already fetched."
                  % ", ".join(inert), file=sys.stderr)
            print("Re-capture with those options instead: "
                  "sgpu scope --ts WINDOW --csv > FILE", file=sys.stderr)
            return 2

        from sgpu.view import collect
        try:
            with open(args.from_file) as fobj:
                text = fobj.read()
            columns, rows = collect.parse(text)
        except OSError as exc:
            print("sgpu view: cannot read %s: %s"
                  % (_cliutil.redact_path(args.from_file),
                     _cliutil.redact_path(exc.strerror or exc)), file=sys.stderr)
            return 2
        except (UnicodeDecodeError, csv.Error, collect.NotJobscopeCsv) as exc:
            print("sgpu view: %s is not `sgpu scope --ts --csv` output: %s"
                  % (_cliutil.redact_path(args.from_file), exc), file=sys.stderr)
            return 2
        fetch = collect.Fetch(columns=tuple(columns), rows=tuple(rows),
                              fetched_at=_mtime(args.from_file),
                              selection="file %s" % _cliutil.redact_path(args.from_file))
    else:
        selection = settings.selection_from_args(args)
        ignored = _ignored_with_jobids(args)
        if ignored:
            print("sgpu view: note: explicit job ids given; ignoring %s" % ", ".join(ignored),
                  file=sys.stderr)

        from sgpu.view import collect, preflight

        problems = preflight.missing_surfaces()
        if problems:
            print("sgpu view: this sgpu scope cannot answer:", file=sys.stderr)
            for problem in problems:
                print("  - %s" % problem, file=sys.stderr)
            print("Run `sgpu view preflight` for the full picture.", file=sys.stderr)
            return 1

        print("sgpu view: fetching %s ..." % selection.summary, file=sys.stderr, flush=True)

        try:
            fetch = collect.fetch(selection)
        except Exception as exc:
            print("sgpu view: fetch failed: %s: %s" % (type(exc).__name__, exc),
                  file=sys.stderr)
            return 1
        def refetch():
            return collect.fetch(selection)

    from sgpu.view import collect

    built = jtree.build(list(fetch.columns), list(fetch.rows))

    if args.summary:
        from sgpu.view import summary as jsummary
        verdicts = collect.classify(fetch)
        if built.is_empty:
            print("(nothing matched %s)" % fetch.selection)
        else:
            print("%s\n" % fetch.selection)
            import shutil
            width = shutil.get_terminal_size((100, 30)).columns
            print("\n".join(jsummary.summary_lines(built, built.metrics, verdicts,
                                                   width=width)))
        return 0

    if args.outline:
        _outline(built, asked=fetch.selection, failed=fetch.failed)
        return 0

    if built.is_empty and not args.from_file:
        print("sgpu view: nothing matched %s" % fetch.selection, file=sys.stderr)
        if selection is not None and selection.mode == "running" and not selection.jobids:
            print("", file=sys.stderr)
            print("No running jobs of yours to show. Try:", file=sys.stderr)
            print("  sgpu view --finished --days 1        your recent finished jobs",
                  file=sys.stderr)
            print("  sgpu view -j JOBID                   one specific job, running or not",
                  file=sys.stderr)
            print("  sgpu view -p PARTITION --all-users   a whole partition (slower)",
                  file=sys.stderr)
        return 0

    if not sys.stdout.isatty():
        print("sgpu view: stdout is not a terminal, so there is nothing to draw on.",
              file=sys.stderr)
        print("Use `sgpu view show --outline` for text output.", file=sys.stderr)
        return 2

    verdicts = collect.classify(fetch)
    reclassify = collect.classify if refetch else None
    colors = collect.colors()
    elapsed = collect.slurm_facts_by_job(selection) if selection else {}

    from sgpu.view import tui
    return tui.launch(built, fetch=fetch, refetch=refetch, verdicts=verdicts,
                      reclassify=reclassify, colors=colors, elapsed=elapsed)


def _mtime(path: str) -> int:
    import os
    try:
        return int(os.path.getmtime(path))
    except OSError:
        import time
        return int(time.time())


def main(argv: list[str] | None = None) -> int:
    from sgpu.view import cli
    return cli.invoke(argv, command="show")
