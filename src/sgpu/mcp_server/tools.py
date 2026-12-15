"""Build read-only scope arguments independently of the MCP extra."""

import re
from typing import Literal

from sgpu.scope.config import Mcp
from sgpu.scope.dcgm import DESCRIPTIONS
from sgpu.scope.units import unit_of

from . import policy
from .runner import Result, Runner, ToolError, run_scope

IDENTITY = ("jobid", "user", "state", "partition", "start", "end", "elapsed_s",
            "nodes", "gpus", "gpu_model")


def _check(jobids: list[str], runner: Runner, config: Mcp) -> None:
    policy.check_jobs(jobids, lambda jobid: resolve_job(jobid, runner=runner, config=config), config)


def list_my_jobs(state: Literal["running", "finished"] = "running", days: int = 1,
                 limit: int = 50, partition: str = "", *, runner: Runner = run_scope,
                 config: Mcp = Mcp()) -> Result:
    """List the calling user's running or recently finished jobs."""
    if state not in ("running", "finished"):
        raise ToolError("state must be running or finished")
    policy.positive(days, "days")
    policy.positive(limit, "limit", allow_zero=True)
    if days > config.max_days:
        raise ToolError("days exceeds max_days (%d)" % config.max_days)
    if partition and re.fullmatch(r"[A-Za-z0-9_.][A-Za-z0-9_.,-]*", partition) is None:
        raise ToolError("invalid partition; use letters, digits, underscores, dots, commas or hyphens")
    args = ["finished", "-D", str(days)] if state == "finished" else []
    caller = policy.caller_name()
    args += ["-u", caller]
    if partition:
        args += ["-p", partition]
    if state == "finished":
        args += ["--max-time", "2m"]
    doc = runner(args, config.timeout)
    rows = doc.get("rows")
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ToolError("cannot list jobs: expected job rows")
    if any(row.get("user") != caller for row in rows):
        raise ToolError("the selection returned a job of another user")
    if limit and len(rows) > limit:
        recent = sorted(rows, key=lambda row: row.get("end") or row.get("start") or 0, reverse=True)
        kept = {id(row) for row in recent[:limit]}
        doc["rows"] = [row for row in rows if id(row) in kept]
        total = len(rows)
        doc.setdefault("warnings", []).append(
            "note: showing the %d most recent of %d jobs; totals cover all %d" % (limit, total, total))
    return doc


def resolve_job(jobid: str, *, runner: Runner = run_scope, config: Mcp = Mcp()) -> Result:
    """Resolve a job's identity without querying Prometheus."""
    policy.validate_jobid(jobid)
    doc = runner([jobid, "--no-dcgm"], config.timeout)
    rows = doc.get("rows")
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise ToolError("cannot resolve job %s: expected one identity row" % jobid)
    row = rows[0]
    if any(key not in row for key in IDENTITY) or not isinstance(row["user"], str) or not row["user"]:
        raise ToolError("cannot resolve job %s: incomplete identity" % jobid)
    identity = {key: row[key] for key in IDENTITY}
    policy.require_owner(jobid, identity, config)
    return identity


def job_summary(jobid: str, level: Literal["job", "gpu", "node"] = "job",
                all_metrics: bool = False, *, runner: Runner = run_scope,
                config: Mcp = Mcp()) -> Result:
    """Measure a job at job, GPU or node granularity."""
    if level not in ("job", "gpu", "node"):
        raise ToolError("level must be job, gpu or node")
    _check([jobid], runner, config)
    args = [jobid]
    if level != "job":
        args += ["--per-" + level]
    if all_metrics:
        args += ["--all-metrics"]
    return runner(args, config.timeout)


def job_stats(jobid: str, window: str = "1h", level: Literal["job", "gpu"] = "job",
              *, runner: Runner = run_scope, config: Mcp = Mcp()) -> Result:
    """Summarize a job's series over a duration window."""
    if not isinstance(window, str) or re.fullmatch(r"[0-9]{1,9}[smhd]", window) is None:
        raise ToolError("invalid window; use digits followed by s, m, h or d")
    seconds = int(window[:-1]) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[window[-1]]
    if seconds > config.max_days * 86400:
        raise ToolError("window exceeds max_days (%d)" % config.max_days)
    if level not in ("job", "gpu"):
        raise ToolError("level must be job or gpu")
    _check([jobid], runner, config)
    return runner([jobid, "--ts", window, "--stats", level], config.timeout)


def verify_job(jobid: str, *, runner: Runner = run_scope, config: Mcp = Mcp()) -> Result:
    """Return the job's verification verdict and figures."""
    _check([jobid], runner, config)
    return runner([jobid, "--verify"], config.timeout)


def compare_jobs(jobids: list[str], *, runner: Runner = run_scope, config: Mcp = Mcp()) -> Result:
    """Measure two or more jobs in one summary document."""
    if not 2 <= len(jobids) <= config.max_jobs:
        raise ToolError("compare_jobs needs 2 to %d job IDs" % config.max_jobs)
    _check(jobids, runner, config)
    return runner(list(jobids), config.timeout)


def describe_metrics(names: list[str] | None = None) -> list[dict[str, str]]:
    """Describe available GPU metrics and their units in process."""
    selected = list(DESCRIPTIONS) if names is None else names
    unknown = [name for name in selected if name not in DESCRIPTIONS]
    if unknown:
        raise ToolError("unknown metrics: %s; valid names: %s"
                        % (", ".join(unknown), ", ".join(DESCRIPTIONS)))
    return [{"name": name, "unit": unit_of(name), "description": DESCRIPTIONS[name]}
            for name in selected]
