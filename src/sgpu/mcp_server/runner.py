"""Execute scope without a shell and return its JSON document."""

import json
import math
import subprocess
import sys
from collections.abc import Callable
from typing import Any

Result = dict[str, Any]
Runner = Callable[[list[str], float], Result]
MAX_OUTPUT = 2 * 1024 * 1024


class ToolError(Exception):
    """A refused or failed read-only tool call."""


def _reject_constant(value: str) -> None:
    raise ValueError("invalid JSON constant: %s" % value)


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON number: %s" % text)
    return value


def run_scope(args: list[str], timeout: float) -> Result:
    """Run one scope subprocess with bounded time and accepted output."""
    argv = [sys.executable, "-m", "sgpu", "scope", *args, "--json"]
    try:
        done = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise ToolError("scope timeout after %g seconds" % timeout) from exc
    except OSError as exc:
        raise ToolError("cannot run scope: %s" % exc) from exc
    if len(done.stdout) > MAX_OUTPUT:
        raise ToolError("output too large; narrow the selection")
    if done.returncode == 2:
        raise ToolError(done.stderr[-4096:].decode("utf-8", errors="replace").strip()
                        or "scope refused the request")
    if done.returncode not in (0, 3):
        text = done.stderr[-4096:].decode("utf-8", errors="replace").strip()
        raise ToolError("scope exited %d: %s" % (done.returncode, text))
    try:
        doc = json.loads(done.stdout, parse_constant=_reject_constant, parse_float=_finite_float)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ToolError("scope returned invalid JSON") from exc
    if not isinstance(doc, dict):
        raise ToolError("scope did not return a JSON document")
    return doc
