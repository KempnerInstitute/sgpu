"""Start the optional read-only stdio server."""

import argparse
import importlib
import sys

DESCRIPTION = """\
Serve read-only job reports to an MCP client over stdio. The client starts
this command and talks to it on standard input and output; do not run it by
hand."""

EPILOG = """\
Add the server on the host where the agent runs:

  claude mcp add -s user sgpu -- sgpu mcp
  codex mcp add sgpu -- sgpu mcp

When sgpu is on another host, start the server over SSH. ssh must log in
without a prompt, with a key or an open ControlMaster connection. Replace
LOGIN with the login host:

  claude mcp add -s user sgpu -- ssh -T LOGIN sgpu mcp
  codex mcp add sgpu -- ssh -T LOGIN sgpu mcp

In a new agent session, /mcp lists the sgpu server and its tools. Then ask
in plain words, for example:

  List my jobs that finished in the last 2 days.
  Summarize job 12345678 per GPU.
  Is job 12345678 idle? Verify it.
  Compare jobs 12345678 and 12345679.
  Which GPU metrics are there, and in which units?

list_my_jobs lists only the calling user's jobs. The tools that take job
IDs refuse another user's job unless [mcp] other_users = true in scope.toml.
They first check the owner of each job with one scope call, then report
with one more. Each scope call may take up to [mcp] timeout seconds (default
150): set the client's tool timeout to cover them. Reference: docs/mcp.md"""


def _parser() -> argparse.ArgumentParser:
    """Build the stdio server command parser without importing MCP."""
    return argparse.ArgumentParser(prog="sgpu mcp", description=DESCRIPTION, epilog=EPILOG,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)


def main(argv: list[str] | None = None) -> int:
    """Parse the stdio server command and return its exit status."""
    parser = _parser()
    try:
        parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code)
    try:
        importlib.import_module("mcp")
    except ModuleNotFoundError as exc:
        if exc.name != "mcp":
            raise
        print('sgpu mcp needs the optional extra: pip install "sgpu-tools[mcp]"', file=sys.stderr)
        return 2
    from sgpu.scope.errors import ScopeError

    from .server import build_server

    try:
        build_server().run(transport="stdio")
    except ScopeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    return 0
