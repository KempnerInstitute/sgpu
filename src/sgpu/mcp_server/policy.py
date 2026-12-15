"""Validate selections and enforce the calling user's ownership."""

import os
import pwd
import re
from collections.abc import Callable

from sgpu.scope.config import Mcp

from .runner import Result, ToolError


def caller_name() -> str:
    """Return the account name for the real user ID."""
    try:
        return pwd.getpwuid(os.getuid()).pw_name
    except KeyError as exc:
        raise ToolError("cannot determine the calling user") from exc


def validate_jobid(jobid: str) -> None:
    """Refuse anything other than a numeric job or array-task ID."""
    if not isinstance(jobid, str) or re.fullmatch(r"[0-9]+(_[0-9]+)?", jobid) is None:
        raise ToolError("invalid job ID; use digits or digits_digits")


def require_owner(jobid: str, identity: Result, config: Mcp) -> None:
    """Refuse another user's job without disclosing their name."""
    if not config.other_users and identity["user"] != caller_name():
        raise ToolError("job %s belongs to another user" % jobid)


def check_jobs(jobids: list[str], resolve_job: Callable[[str], Result], config: Mcp) -> None:
    """Validate all IDs before resolving their owners."""
    for jobid in jobids:
        validate_jobid(jobid)
    if not config.other_users:
        for jobid in dict.fromkeys(jobids):
            resolve_job(jobid)


def positive(value: int, name: str, allow_zero: bool = False) -> None:
    """Refuse nonintegral or out-of-range selection limits."""
    if isinstance(value, bool) or not isinstance(value, int) or value < (0 if allow_zero else 1):
        raise ToolError("%s must be %s" % (name, "a non-negative integer" if allow_zero else "positive"))
