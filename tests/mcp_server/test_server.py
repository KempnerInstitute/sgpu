"""Optional dependency, layering and MCP protocol."""

import ast
import importlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from sgpu import cli


def test_missing_extra(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "mcp", None)
    assert cli.main(["mcp"]) == 2
    assert capsys.readouterr().err.strip() == (
        'sgpu mcp needs the optional extra: pip install "sgpu-tools[mcp]"')


@pytest.mark.parametrize("help_flag", ["-h", "--help"])
def test_help_and_extra_arguments(monkeypatch, capsys, help_flag):
    from sgpu.mcp_server.cli import main
    monkeypatch.setitem(sys.modules, "mcp", None)
    assert cli.main(["mcp", help_flag]) == 0
    assert "stdio" in capsys.readouterr().out
    assert main(["--all-users"]) == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_help_prints_client_setup_and_examples(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "mcp", None)
    assert cli.main(["mcp", "--help"]) == 0
    out = capsys.readouterr().out
    lines = [line.strip() for line in out.splitlines()]
    expected = ["claude mcp add -s user sgpu -- sgpu mcp", "codex mcp add sgpu -- sgpu mcp",
                "claude mcp add -s user sgpu -- ssh -T LOGIN sgpu mcp",
                "codex mcp add sgpu -- ssh -T LOGIN sgpu mcp",
                "List my jobs that finished in the last 2 days."]
    positions = [lines.index(line) for line in expected]
    assert positions == sorted(positions)
    assert "/mcp lists the sgpu server" in out
    assert "docs/mcp.md" in out
    assert all(len(line) <= 79 for line in out.splitlines())


def test_no_sweep_or_store_imports():
    root = Path(__file__).resolve().parents[2] / "src" / "sgpu" / "mcp_server"
    for path in root.glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
                if node.module == "sgpu":
                    names += ["sgpu." + alias.name for alias in node.names]
            else:
                continue
            assert not any(name.startswith(("sgpu.sweep", "sgpu.store")) for name in names), path


def test_protocol():
    pytest.importorskip("mcp")
    import anyio
    from mcp.client.client import Client

    from sgpu.mcp_server.server import build_server
    from sgpu.scope.config import Mcp

    def run(args, timeout):
        raise AssertionError("describe_metrics must not run scope")

    async def check():
        async with Client(build_server(runner=run, config=Mcp()), mode="legacy") as client:
            listed = await client.list_tools()
            assert {tool.name for tool in listed.tools} == {
                "list_my_jobs", "resolve_job", "job_summary", "job_stats",
                "verify_job", "compare_jobs", "describe_metrics"}
            result = await client.call_tool("describe_metrics", {"names": ["GPU%"]})
            assert not result.is_error
            assert json.loads(result.content[0].text)[0]["name"] == "GPU%"

    anyio.run(check)


@pytest.mark.parametrize("owner", ["me", "private-owner"])
def test_protocol_job_summary(monkeypatch, owner):
    pytest.importorskip("mcp")
    import anyio
    from mcp.client.client import Client

    from sgpu.mcp_server import policy
    from sgpu.mcp_server.server import build_server
    from sgpu.scope.config import Mcp

    monkeypatch.setattr(policy, "caller_name", lambda: "me")
    calls = []
    identity = {"rows": [dict(jobid="12", user=owner, state="RUNNING", partition="gpu",
                             start=1, end=None, elapsed_s=10, nodes=1, gpus=2, gpu_model="A100")]}
    doc = {"schema": "sgpu.scope/1", "rows": [{"jobid": "12", "values": {"GPU%": 30}}],
           "partial": False}

    def run(args, timeout):
        calls.append((args, timeout))
        if len(calls) == 1:
            assert args == ["12", "--no-dcgm"]
            return identity
        assert args == ["12", "--per-gpu", "--all-metrics"]
        return doc

    async def check():
        server = build_server(runner=run, config=Mcp(timeout=7))
        async with Client(server, mode="legacy") as client:
            result = await client.call_tool("job_summary", {
                "jobid": "12", "level": "gpu", "all_metrics": True})
            text = result.content[0].text
            if owner != "me":
                assert result.is_error
                assert "belongs to another user" in text
                assert owner not in text
            else:
                assert not result.is_error
                assert json.loads(text) == doc

    anyio.run(check)
    expected = [(["12", "--no-dcgm"], 7)]
    if owner == "me":
        expected.append((["12", "--per-gpu", "--all-metrics"], 7))
    assert calls == expected


@pytest.mark.parametrize("outcome,status,message", [
    ("config_error", 2, "invalid MCP configuration\n"),
    ("interrupt", 130, ""),
    ("normal", 0, ""),
])
def test_cli_server_outcomes(monkeypatch, capsys, outcome, status, message):
    from sgpu.mcp_server import cli as mcp_cli
    from sgpu.scope.errors import ScopeError

    try:
        importlib.import_module("mcp")
    except ModuleNotFoundError as exc:
        if exc.name != "mcp":
            raise
        monkeypatch.setitem(sys.modules, "mcp", ModuleType("mcp"))
        server = ModuleType("sgpu.mcp_server.server")
        monkeypatch.setitem(sys.modules, "sgpu.mcp_server.server", server)
    else:
        server = importlib.import_module("sgpu.mcp_server.server")

    calls = []

    def run(*, transport):
        calls.append(transport)
        if outcome == "interrupt":
            raise KeyboardInterrupt

    def build():
        if outcome == "config_error":
            raise ScopeError("invalid MCP configuration")
        return SimpleNamespace(run=run)

    monkeypatch.setattr(server, "build_server", build, raising=False)
    assert mcp_cli.main([]) == status
    assert capsys.readouterr().err == message
    assert calls == ([] if outcome == "config_error" else ["stdio"])
