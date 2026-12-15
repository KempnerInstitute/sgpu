"""Register typed read-only tools on the stdio MCP server."""

import json
from functools import partial, wraps
from typing import Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError as MCPToolError
from mcp.types import ToolAnnotations

from sgpu.scope.config import Mcp, load_config

from . import tools
from .runner import Result, Runner, ToolError, run_scope


def build_server(*, runner: Runner = run_scope, config: Mcp | None = None) -> MCPServer:
    """Build a server without starting its transport."""
    config = load_config().mcp if config is None else config
    server = MCPServer("sgpu")
    call = partial(_call, runner=runner, config=config)

    def register(function):
        @wraps(function)
        def guarded(*args, **kwargs):
            try:
                return json.dumps(function(*args, **kwargs), allow_nan=False)
            except ToolError as exc:
                raise MCPToolError(str(exc)) from exc
        return server.tool(description=function.__doc__, annotations=ToolAnnotations(
            readOnlyHint=True, destructiveHint=False, openWorldHint=False),
            structured_output=False)(guarded)

    @register
    def list_my_jobs(state: Literal["running", "finished"] = "running", days: int = 1,
                     limit: int = 50, partition: str = "") -> Result:
        """List your running or recently finished jobs."""
        return call(tools.list_my_jobs, state=state, days=days, limit=limit, partition=partition)

    @register
    def resolve_job(jobid: str) -> Result:
        """Resolve your job's identity without querying Prometheus."""
        return call(tools.resolve_job, jobid=jobid)

    @register
    def job_summary(jobid: str, level: Literal["job", "gpu", "node"] = "job",
                    all_metrics: bool = False) -> Result:
        """Measure your job at job, GPU or node granularity."""
        return call(tools.job_summary, jobid=jobid, level=level, all_metrics=all_metrics)

    @register
    def job_stats(jobid: str, window: str = "1h", level: Literal["job", "gpu"] = "job") -> Result:
        """Summarize your job's series over a duration window."""
        return call(tools.job_stats, jobid=jobid, window=window, level=level)

    @register
    def verify_job(jobid: str) -> Result:
        """Return your job's verification verdict and figures."""
        return call(tools.verify_job, jobid=jobid)

    @register
    def compare_jobs(jobids: list[str]) -> Result:
        """Measure two or more of your jobs in one summary document."""
        return call(tools.compare_jobs, jobids=jobids)

    @register
    def describe_metrics(names: list[str] | None = None) -> list[dict[str, str]]:
        """Describe available GPU metrics and their units."""
        return tools.describe_metrics(names)

    return server


def _call(function, *, runner: Runner, config: Mcp, **kwargs) -> Result:
    return function(**kwargs, runner=runner, config=config)
