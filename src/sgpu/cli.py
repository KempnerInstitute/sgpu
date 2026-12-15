import importlib
import os
import sys

import click
import typer
from typer.core import TyperGroup

from sgpu import _cliutil

SUBAPPS: dict[str, tuple[str, str]] = {
    "scope": ("sgpu.scope.cli", "measure jobs: GPU, CPU, memory, efficiency, per-scrape series"),
    "sweep": ("sgpu.sweep.cli", "find idle GPU jobs; record, and notify only when armed"),
    "view": ("sgpu.view.cli", "browse measurements as a terminal tree"),
    "store": ("sgpu.store.cli", "collect finished jobs and their series into a local archive"),
    "report": ("sgpu.report.cli", "one HTML page with the averaged table and the series"),
    "mcp": ("sgpu.mcp_server.cli", "serve read-only job reports to an MCP client over stdio"),
}


def _forwarder(name: str, module: str, blurb: str) -> click.Command:
    """Forwards argv to ``module.main``. ``help_option_names=[]`` lets the forwarded parser answer --help."""

    @click.command(name=name, short_help=blurb, add_help_option=False,
                   context_settings={"allow_extra_args": True,
                                     "ignore_unknown_options": True,
                                     "help_option_names": []})
    @click.argument("args", nargs=-1, type=click.UNPROCESSED)
    def command(args: tuple[str, ...]) -> None:
        main = importlib.import_module(module).main
        raise SystemExit(main(list(args)) or 0)

    return command


class LazyRoot(TyperGroup):
    """Subcommands named, not imported, until one is dispatched to."""

    def list_commands(self, ctx: click.Context) -> list[str]:
        return list(SUBAPPS)

    def get_command(self, ctx: click.Context, name: str) -> click.Command | None:
        entry = SUBAPPS.get(name)
        if entry is None:
            return None
        module, blurb = entry
        return _forwarder(name, module, blurb)

    def format_commands(self, ctx: click.Context, formatter) -> None:
        """Render the tools from the table, importing none of them."""
        with formatter.section("Commands"):
            formatter.write_dl([(name, SUBAPPS[name][1]) for name in self.list_commands(ctx)])


app = typer.Typer(
    cls=LazyRoot,
    name="sgpu",
    help="Slurm GPU telemetry: measure a job, sweep idle GPUs, browse it as a tree.",
    epilog="Each tool documents itself: `sgpu scope --help`, `sgpu sweep --help`, "
           "`sgpu view --help`, `sgpu store --help`, `sgpu report --help`.",
    rich_markup_mode=None,
    add_completion=False,
    pretty_exceptions_enable=False,
    no_args_is_help=True,
)


@app.callback()
def root(
    _version_flag: bool = typer.Option(
        False, "-V", "--version", is_eager=True, expose_value=False, callback=_cliutil.version_callback,
        help="print the sgpu version, which every sgpu tool shares, and exit"),
) -> None:
    """Nothing to do here: the work belongs to the subcommands."""


def main(argv: list[str] | None = None) -> int:
    """``argv`` -> exit code. ``standalone_mode=False`` returns exit codes instead of raising SystemExit."""
    args = list(sys.argv[1:] if argv is None else argv)
    command = typer.main.get_command(app)
    try:
        return command.main(args=args, prog_name="sgpu", standalone_mode=False) or 0
    except _cliutil.EXITS as exit_:
        return int(exit_.exit_code)
    except SystemExit as exit_:
        return _cliutil.exit_status(exit_)
    except _cliutil.USAGE_ERRORS as exc:
        exc.show()
        return exc.exit_code
    except _cliutil.ABORTS:
        return 130


def subcommand_main() -> None:
    """Run sgpu-X ARGS through app as sgpu X ARGS for each X in SUBAPPS; any other name as plain sgpu."""
    prefix, _, tool = os.path.basename(sys.argv[0]).partition("-")
    args = sys.argv[1:]
    if prefix == "sgpu" and tool in SUBAPPS:
        args = [tool, *args]
    app(args=args, prog_name="sgpu")
