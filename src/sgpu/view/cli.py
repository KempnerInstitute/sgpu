import sys

import click
import typer
from typer.core import TyperGroup

from sgpu import _cliutil, _legacy
from sgpu.view import settings

_LEGACY_TABLE = "VIEW"


def _refuse_stale_env(tool, table, argv):
    """Print and return 2 when a legacy name is still in use alone.

    Policy: :func:`sgpu._legacy.refuse_stale`.
    """
    return _legacy.refuse_stale(tool, table, argv, settings.legacy_config_pairs)


class ViewGroup(TyperGroup):
    """``sgpu view -j 123`` runs ``show``; ``sgpu view prefligt`` is refused, never guessed."""

    DEFAULT = "show"

    def format_epilog(self, ctx, formatter) -> None:
        """Keep the examples block's line breaks; Click would rewrap them into one paragraph."""
        _cliutil.write_raw(formatter, self.epilog, indent=2)

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        if not args or (args[0].startswith("-") and args[0] not in _legacy.ASKS_FOR_HELP):
            args = [self.DEFAULT] + list(args)
        return super().parse_args(ctx, args)


app = typer.Typer(
    cls=ViewGroup,
    name="view",
    help="Walk the measurement layer's per-scrape output as a terminal tree: "
         "user -> job -> node -> GPU -> sample. Read-only.",
    epilog="With no command, opens the tree: `sgpu view -j 12345`, running or finished, "
           "whichever the job turns out to be.\n"
           "Name the mode to be sure of it, exactly as `sgpu scope` does:\n"
           "  sgpu view finished -p gpu\n"
           "  sgpu view finished -j 12345\n"
           "  sgpu view finished -u alice\n"
           "  sgpu view running  -p gpu",
    rich_markup_mode=None,
    add_completion=False,
    pretty_exceptions_enable=False,
)


@app.callback()
def _root(
    _version_flag: bool = typer.Option(
        False, "-V", "--version", is_eager=True, expose_value=False, callback=_cliutil.version_callback,
        help="print the sgpu version, which every sgpu tool shares, and exit"),
) -> None:
    """Nothing to do here: the work belongs to the subcommands."""


Config = typer.Option(None, "-c", "--config", metavar="PATH",
                      help="the view.toml to read (default: $SGPU_VIEW_CONFIG, then "
                           "<checkout>/configfiles/view.toml, then <checkout>/view.toml, "
                           "then ~/.config/sgpu/view.toml). It never replaces scope.toml, "
                           "which $SGPU_SCOPE_CONFIG or the scope search order names")


MODES = ("running", "finished")


@app.command("finished", help="finished jobs (default window: the last day)")
@app.command("running", help="jobs running right now")
@app.command("show")
def show_command(
    ctx: typer.Context,
    jobid: list[str] = typer.Option([], "-j", "--jobid", metavar="ID",
                                    help="report these job ids (repeatable); implies a "
                                         "narrow, cheap fetch"),
    user: str | None = typer.Option(None, "-u", "--user", help="only this user's jobs"),
    account: str | None = typer.Option(None, "-A", "--account",
                                          help="only this account's jobs"),
    partition: str | None = typer.Option(None, "-p", "--partition",
                                            help="only this partition"),
    all_users: bool | None = typer.Option(None, "--all-users",
                                             help="every user, not just yours"),
    finished: bool | None = typer.Option(None, "--finished",
                                            help="report finished jobs instead of "
                                                 "running ones"),
    days: int | None = typer.Option(None, "-D", "--days", metavar="N",
                                       help="finished: jobs in the last N days, N 1 or "
                                            "more (default 1); implies --finished"),
    lastn: int | None = typer.Option(None, "-N", "--lastn", metavar="N",
                                        help="finished: the most recent N jobs, N 1 or "
                                             "more; implies --finished"),
    starttime: str | None = typer.Option(None, "-S", "--starttime", metavar="TIME",
                                            help="finished: window start, e.g. 2026-07-15 "
                                                 "or 2026-07-15T09:00:00; without -E, "
                                                 "that day alone"),
    endtime: str | None = typer.Option(None, "-E", "--endtime", metavar="TIME",
                                          help="finished: window end, same format as -S"),
    state: str | None = typer.Option(None, "-t", "--state", metavar="STATE",
                                        help="finished: which endings to include, from "
                                             "completed (default), failed, timeout, "
                                             "canceled, or all; comma-separated"),
    min_elapsed: str | None = typer.Option(None, "--min-elapsed", metavar="DUR",
                                              help="skip jobs shorter than this (30m, 2h); "
                                                   "the cheapest way to cut query count"),
    window: str | None = typer.Option(None, "--window", metavar="DUR",
                                         help="fetch only the last DUR of each series "
                                              "(default 1h)"),
    step: int | None = typer.Option(None, "--step", metavar="SECONDS",
                                       help="scrape step; omit to let the measurement "
                                            "layer choose"),
    all_metrics: bool | None = typer.Option(None, "--all-metrics",
                                               help="widen to [metrics] extended; more "
                                                    "columns, more queries"),
    config: str | None = Config,
    from_file: str | None = typer.Option(None, "--from", metavar="FILE",
                                            help="replay a captured `sgpu scope --ts --csv` "
                                                 "file instead of fetching (costs no "
                                                 "Prometheus queries)"),
    outline: bool = typer.Option(False, "--outline",
                                 help="print the tree as text and exit, instead of "
                                      "opening the terminal interface"),
    summary: bool = typer.Option(False, "--summary",
                                 help="print the group summary as text and exit: bars, "
                                      "GOOD/OK/BAD counts, and jobs ranked worst first"),
) -> None:
    """Open the tree for a selection (the default command)."""
    from sgpu.view import show
    mode = ctx.info_name if ctx.info_name in MODES else None
    raise typer.Exit(show.run(settings.ShowArgs(
        jobid=tuple(jobid or ()), user=user, account=account, partition=partition,
        all_users=all_users, finished=finished, mode=mode, days=days, lastn=lastn,
        starttime=starttime, endtime=endtime, state=state, min_elapsed=min_elapsed,
        window=window, step=step, all_metrics=all_metrics, config=config,
        from_file=from_file, outline=outline, summary=summary)))


@app.command("preflight")
def preflight_command(config: str | None = Config) -> None:
    """Check the measurement layer this tool would use, and the endpoint behind it."""
    from sgpu.view import preflight
    raise typer.Exit(preflight.run(config))


@app.command("config")
def config_command(
    config: str | None = Config,
    example: bool = typer.Option(False, "--example",
                                 help="print an example configuration to copy"),
) -> None:
    """Show the resolved configuration and where each value came from."""
    from sgpu.view import config_cmd
    raise typer.Exit(config_cmd.run(config, example))


def invoke(argv: list[str] | None = None, command: str | None = None) -> int:
    """``argv`` -> exit code. ``standalone_mode=False`` returns exit codes instead of raising SystemExit."""
    args = list(sys.argv[1:] if argv is None else argv)
    if command is not None:
        args = [command] + args
    group = typer.main.get_command(app)
    try:
        return group.main(args=args, prog_name="sgpu view", standalone_mode=False) or 0
    except _cliutil.EXITS as exit_:
        return int(exit_.exit_code)
    except SystemExit as exit_:
        return _cliutil.exit_status(exit_)
    except _cliutil.USAGE_ERRORS as exc:
        exc.show()
        return exc.exit_code
    except settings.ConfigError as exc:
        print("view: %s" % exc, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    except BrokenPipeError:
        return 0


def main(argv: list[str] | None = None) -> int:
    """Dispatch to a subcommand, or to ``show`` when none is named."""
    args = list(sys.argv[1:] if argv is None else argv)
    status = _refuse_stale_env("sgpu view", _LEGACY_TABLE, args)
    if status:
        return status
    return invoke(args)
