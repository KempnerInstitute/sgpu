"""Read-only tool arguments and ownership boundaries."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from sgpu.mcp_server import tools
from sgpu.mcp_server.runner import ToolError
from sgpu.scope.config import Mcp
from sgpu.scope.dcgm import DESCRIPTIONS
from sgpu.scope.units import unit_of


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(tools.policy, "caller_name", lambda: "me")
    calls = []
    row = dict(jobid="12", user="me", state="RUNNING", partition="gpu", start=1, end=None,
               elapsed_s=10, nodes=1, gpus=2, gpu_model="A100", values={"GPU%": 30})
    doc = {"schema": "sgpu.scope/1", "rows": [row], "partial": False}

    def run(args, timeout):
        calls.append((args, timeout))
        return doc

    return run, calls, doc


@pytest.mark.parametrize("name,kwargs,argv", [
    ("list_my_jobs", {}, ["-u", "me"]),
    ("list_my_jobs", {"partition": "gpu"}, ["-u", "me", "-p", "gpu"]),
    ("list_my_jobs", {"partition": "gpu_1,gpu-2.example"}, ["-u", "me", "-p", "gpu_1,gpu-2.example"]),
    ("list_my_jobs", {"state": "finished", "days": 2, "limit": 4, "partition": "gpu"},
     ["finished", "-D", "2", "-u", "me", "-p", "gpu", "--max-time", "2m"]),
    ("list_my_jobs", {"state": "finished", "limit": 0},
     ["finished", "-D", "1", "-u", "me", "--max-time", "2m"]),
    ("job_summary", {"jobid": "12"}, ["12"]),
    ("job_summary", {"jobid": "12", "level": "gpu", "all_metrics": True},
     ["12", "--per-gpu", "--all-metrics"]),
    ("job_summary", {"jobid": "12", "level": "node"}, ["12", "--per-node"]),
    ("job_stats", {"jobid": "12"}, ["12", "--ts", "1h", "--stats", "job"]),
    ("job_stats", {"jobid": "12", "window": "30m", "level": "gpu"},
     ["12", "--ts", "30m", "--stats", "gpu"]),
    ("verify_job", {"jobid": "12"}, ["12", "--verify"]),
    ("compare_jobs", {"jobids": ["12", "13_2"]}, ["12", "13_2"]),
])
def test_argv_and_document(fake, name, kwargs, argv):
    run, calls, doc = fake
    assert getattr(tools, name)(**kwargs, runner=run) is doc
    assert calls[-1] == (argv, 150)
    ids = kwargs.get("jobids", [kwargs["jobid"]] if "jobid" in kwargs else [])
    assert [args for args, _timeout in calls[:-1]] == [[jobid, "--no-dcgm"] for jobid in ids]


def test_resolve_returns_only_identity(fake):
    run, calls, doc = fake
    identity = tools.resolve_job("12", runner=run)
    assert identity == {key: value for key, value in doc["rows"][0].items() if key != "values"}
    assert calls == [(["12", "--no-dcgm"], 150)]


@pytest.mark.parametrize("jobids", [["12", "13"], ["12", "12"]])
def test_owner_checked_once_per_job(fake, monkeypatch, jobids):
    run, calls, _doc = fake
    checked = []
    require_owner = tools.policy.require_owner

    def check(jobid, identity, config):
        checked.append(jobid)
        require_owner(jobid, identity, config)

    monkeypatch.setattr(tools.policy, "require_owner", check)
    tools.compare_jobs(jobids, runner=run)
    assert checked == list(dict.fromkeys(jobids))
    assert [args for args, _timeout in calls[:-1]] == [
        [jobid, "--no-dcgm"] for jobid in dict.fromkeys(jobids)]


@pytest.mark.parametrize("name,kwargs", [
    ("resolve_job", {"jobid": "12"}),
    ("job_summary", {"jobid": "12"}),
    ("job_stats", {"jobid": "12"}),
    ("verify_job", {"jobid": "12"}),
    ("compare_jobs", {"jobids": ["12", "13"]}),
])
def test_other_owner_never_measured(fake, name, kwargs):
    run, calls, doc = fake
    doc["rows"][0]["user"] = "private-owner"
    with pytest.raises(ToolError, match="job 12 belongs to another user") as error:
        getattr(tools, name)(**kwargs, runner=run)
    assert "private-owner" not in str(error.value)
    assert calls == [(["12", "--no-dcgm"], 150)]
    calls.clear()
    getattr(tools, name)(**kwargs, runner=run, config=replace(Mcp(), other_users=True))
    assert len(calls) == 1
    if name != "resolve_job":
        assert "--no-dcgm" not in calls[0][0]


@pytest.mark.parametrize("name,kwargs", [
    ("list_my_jobs", {"days": 15}),
    ("list_my_jobs", {"partition": "--all-users"}),
    ("list_my_jobs", {"partition": ",gpu"}),
    ("list_my_jobs", {"partition": "gpu --all-users"}),
    ("list_my_jobs", {"partition": "gpu\n"}),
    ("compare_jobs", {"jobids": ["1"]}),
    ("compare_jobs", {"jobids": [str(n) for n in range(9)]}),
    ("compare_jobs", {"jobids": ["1", "--all-users"]}),
    ("resolve_job", {"jobid": "1\n"}),
    ("job_summary", {"jobid": "1;id"}),
    ("verify_job", {"jobid": "1.0"}),
    ("job_stats", {"jobid": "1", "window": "1h --all-users"}),
    ("job_stats", {"jobid": "1", "window": "1h\n"}),
    ("job_stats", {"jobid": "1", "window": "1" * 5000 + "s"}),
    ("job_summary", {"jobid": "1", "level": "invalid"}),
])
def test_invalid_arguments_never_run(fake, name, kwargs):
    run, calls, _doc = fake
    with pytest.raises(ToolError):
        getattr(tools, name)(**kwargs, runner=run)
    assert calls == []


def test_metric_descriptions():
    name = next(iter(DESCRIPTIONS))
    assert tools.describe_metrics([name]) == [
        {"name": name, "unit": unit_of(name), "description": DESCRIPTIONS[name]}]
    assert len(tools.describe_metrics()) == len(DESCRIPTIONS)
    with pytest.raises(ToolError) as error:
        tools.describe_metrics(["unknown"])
    assert all(name in str(error.value) for name in DESCRIPTIONS)


def test_empty_identity_is_explicit_error(fake):
    run, _calls, doc = fake
    doc["rows"] = []
    with pytest.raises(ToolError, match="cannot resolve job"):
        tools.resolve_job("12", runner=run)


def test_owner_uses_real_uid(monkeypatch):
    monkeypatch.setattr(tools.policy.os, "getuid", lambda: 1234)

    def lookup(uid):
        assert uid == 1234
        return SimpleNamespace(pw_name="me")

    monkeypatch.setattr(tools.policy.pwd, "getpwuid", lookup)
    monkeypatch.setenv("USER", "private-owner")
    monkeypatch.setenv("LOGNAME", "private-owner")
    tools.policy.require_owner("12", {"user": "me"}, Mcp())
    with pytest.raises(ToolError, match="belongs to another user"):
        tools.policy.require_owner("12", {"user": "private-owner"}, Mcp())


def test_unknown_uid_is_a_tool_error(monkeypatch):
    def lookup(uid):
        raise KeyError(uid)

    monkeypatch.setattr(tools.policy.pwd, "getpwuid", lookup)
    with pytest.raises(ToolError, match="cannot determine the calling user"):
        tools.policy.require_owner("12", {"user": "me"}, Mcp())


@pytest.mark.parametrize("state", ["running", "finished"])
def test_list_keeps_the_most_recent_rows_up_to_limit(fake, state):
    run, calls, doc = fake
    doc["warnings"] = []
    first = doc["rows"][0]
    rows = [dict(first, jobid="10", start=5, end=None if state == "running" else 50),
            dict(first, jobid="11", start=9, end=None if state == "running" else 90),
            dict(first, jobid="12", start=7, end=None if state == "running" else 70)]
    doc["rows"] = list(rows)
    listed = tools.list_my_jobs(state=state, limit=2, runner=run)
    assert [row["jobid"] for row in listed["rows"]] == ["11", "12"]
    assert listed["warnings"] == ["note: showing the 2 most recent of 3 jobs; totals cover all 3"]
    assert "-N" not in calls[0][0]
    doc["rows"], doc["warnings"] = list(rows), []
    assert tools.list_my_jobs(state=state, limit=0, runner=run) == dict(doc, rows=rows, warnings=[])


@pytest.mark.parametrize("state", ["running", "finished"])
@pytest.mark.parametrize("other_users", [False, True])
def test_list_refuses_other_owner(fake, state, other_users):
    run, calls, doc = fake
    doc["rows"].append(dict(doc["rows"][0], user="private-owner"))
    with pytest.raises(ToolError) as error:
        tools.list_my_jobs(state=state, runner=run, config=replace(Mcp(), other_users=other_users))
    assert str(error.value) == "the selection returned a job of another user"
    assert len(calls) == 1


@pytest.mark.parametrize("window", ["3d", "49h", "2881m", "172801s"])
def test_stats_window_limit_never_runs(fake, window):
    run, calls, _doc = fake
    with pytest.raises(ToolError, match="window exceeds max_days"):
        tools.job_stats("12", window=window, runner=run, config=replace(Mcp(), max_days=2))
    assert calls == []


@pytest.mark.parametrize("window", ["2d", "48h", "2880m", "172800s"])
def test_stats_window_at_limit(fake, window):
    run, calls, doc = fake
    assert tools.job_stats("12", window=window, runner=run, config=replace(Mcp(), max_days=2)) is doc
    assert calls[-1] == (["12", "--ts", window, "--stats", "job"], 150)
