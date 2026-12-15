"""Subprocess documents and explicit failures."""

import json
import subprocess
import sys

import pytest

from sgpu.mcp_server import runner


@pytest.mark.parametrize("status", [0, 3])
def test_success_and_partial(monkeypatch, status):
    doc = {"schema": "sgpu.scope/1", "partial": status == 3, "rows": []}

    def run(argv, **kwargs):
        assert argv == [sys.executable, "-m", "sgpu", "scope", "12", "--json"]
        assert kwargs == {"stdin": subprocess.DEVNULL, "capture_output": True, "timeout": 7}
        return subprocess.CompletedProcess(argv, status, json.dumps(doc).encode(), b"")

    monkeypatch.setattr(runner.subprocess, "run", run)
    assert runner.run_scope(["12"], 7) == doc


@pytest.mark.parametrize("status,stdout,stderr,message", [
    (2, b"", b"refused selection", "refused selection"),
    (2, b"", b"x" * 5000 + b"last failure", "last failure"),
    (1, b"", b"x" * 5000 + b"last failure", "last failure"),
    (0, b"x" * (2 * 1024 * 1024 + 1), b"", "output too large; narrow the selection"),
    (0, b"not JSON", b"", "invalid JSON"),
    (0, b"[]", b"", "JSON document"),
])
def test_failures(monkeypatch, status, stdout, stderr, message):
    monkeypatch.setattr(runner.subprocess, "run",
                        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], status, stdout, stderr))
    with pytest.raises(runner.ToolError, match=message) as error:
        runner.run_scope([], 7)
    if status in (1, 2):
        assert len(str(error.value)) <= 4200


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"])
def test_nonfinite_json(monkeypatch, constant):
    stdout = ('{"rows": [{"value": %s}]}' % constant).encode()
    monkeypatch.setattr(runner.subprocess, "run",
                        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, stdout, b""))
    with pytest.raises(runner.ToolError, match="invalid JSON"):
        runner.run_scope([], 7)


@pytest.mark.parametrize("status", [1, 2])
def test_stderr_tail(monkeypatch, status):
    stderr = b"private prefix" + b"x" * 4096
    monkeypatch.setattr(runner.subprocess, "run",
                        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], status, b"", stderr))
    with pytest.raises(runner.ToolError) as error:
        runner.run_scope([], 7)
    expected = "x" * 4096
    assert str(error.value) == (expected if status == 2 else "scope exited 1: " + expected)


def test_timeout(monkeypatch):
    def run(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr(runner.subprocess, "run", run)
    with pytest.raises(runner.ToolError, match="timeout.*7"):
        runner.run_scope([], 7)
