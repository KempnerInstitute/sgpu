import base64
import contextlib
import dataclasses
import errno
import http.client
import io
import itertools
import json
import os
import pathlib
import re
import socket
import stat
import subprocess
import time
import urllib.error

import pytest

from sgpu.sweep import (
    cli,
    decision,
    disruption,
    email_user,
    health_gate,
    kill_jobs,
    load_actions,
    load_store,
    oauth_mail,
    recipients_cmd,
    records,
    scheduler,
    settings,
    user_group,
    vocabulary,
)
from sgpu.sweep import load_store as load_sqlite
from sgpu.sweep.sweep import Evidence
from tests.destinations import locked_directory

from .conftest import judged_health, round_record

pytestmark = pytest.mark.usefixtures("cancels_jobs")


@pytest.fixture(autouse=True)
def _gates_pass(monkeypatch):
    """The tests here do not judge runs; test_email_hold.py covers the hold of the standalone step."""
    monkeypatch.setattr(email_user, "held_in", lambda store, grouped: {})


def _observation(jobid="100", user="alice", account="lab", partition="gpu",
                 qualified=True, run_id="R1", gpu_qualified=False, nodes=1):
    return {
        "run_id": run_id, "partition": partition, "jobid": jobid,
        "name": "train", "user": user, "account": account,
        "label": "wasteful", "verdict": "wasteful", "withheld": "",
        "qualified": qualified, "gpu_qualified": gpu_qualified,
        "summary": "never ran: GPU%% peak 0.0",
        "observed_at": run_id, "window": "180m",
        "start_s": 1_790_000_000, "gpus_alloc": 1, "nodes": nodes,
    }


def _artifact(tmp_path, records, name="idle_gpu.jsonl.last"):
    path = tmp_path / name
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return str(path)


def _swept():
    """A health snapshot that says only when the sweep ran and the window it judged, which is
    all a round that skips the health gate reads from one."""
    return {"swept_at": records.utcnow(), "window": "180m"}


def _swept_beside(artifact):
    """Writes :func:`_swept` as the snapshot of the artifact at ``artifact``, and returns
    ``artifact``."""
    pathlib.Path(artifact.replace(".jsonl.last", ".health.json")).write_text(
        json.dumps(_swept()))
    return artifact


@pytest.fixture(autouse=True)
def _kill_allowlist(tmp_path_factory, monkeypatch):
    path = tmp_path_factory.mktemp("config") / "allowlist.toml"
    path.write_text('[kill.only]\npartitions = ["gpu"]\n')
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(path))
    settings._CONFIG_CACHE.clear()


@pytest.fixture(autouse=True)
def _no_exclusions(monkeypatch):
    monkeypatch.delenv("SGPU_SWEEP_NEVER_KILL", raising=False)
    monkeypatch.delenv("SGPU_SWEEP_RECIPIENTS", raising=False)
    monkeypatch.delenv("SGPU_SWEEP_MAIL_DOMAIN", raising=False)
    monkeypatch.delenv(email_user.CACHE_ENV, raising=False)
    monkeypatch.delenv(email_user.COPY_ENV, raising=False)
    monkeypatch.delenv(email_user.RETIRED_REDIRECT_ENV, raising=False)


def test_only_confirmed_jobs_are_selected():
    decisions = kill_jobs.decide([
        _observation(jobid="1", qualified=True),
        _observation(jobid="2", qualified=False),
    ], spare=[])
    assert [d.jobid for d in decisions] == ["1"]


def test_a_withheld_job_is_never_selected():
    record = _observation(jobid="3", qualified=False)
    record["verdict"] = "wasteful"
    record["withheld"] = "thin"
    assert kill_jobs.decide([record], spare=[]) == []


def test_an_excluded_account_is_spared_visibly():
    decisions = kill_jobs.decide([_observation(account="kempner_dev")],
                                 spare=["kempner_dev"])
    assert len(decisions) == 1
    assert decisions[0].status == "skipped"
    assert "kempner_dev" in decisions[0].detail


def test_an_excluded_user_is_spared_too():
    decisions = kill_jobs.decide([_observation(user="root")], spare=["root"])
    assert decisions[0].status == "skipped"


def test_a_decision_carries_what_the_later_steps_need(tmp_path):
    decisions = kill_jobs.decide([_observation()], spare=[])
    for field in ("jobid", "user", "account", "partition", "run_id", "name", "summary",
                  "status", "decided_at", "action", "target"):
        assert getattr(decisions[0], field), field


def test_no_confirmed_jobs_writes_no_file(tmp_path):
    status, written = kill_jobs.decide_records([_observation(qualified=False)], None,
                                               str(tmp_path))
    assert (status, written) == (0, None)
    assert list(tmp_path.iterdir()) == []


def test_a_missing_artifact_is_reported_not_raised(tmp_path, capsys):
    assert kill_jobs.run([str(tmp_path / "absent.jsonl.last")], str(tmp_path)) == 1
    assert "nothing was loaded" in capsys.readouterr().err


def test_the_send_seam_does_nothing_by_default():
    assert email_user.send(email_user.EmailMessage()) == ("planned", "")


def test_nothing_in_the_pipeline_reaches_off_the_host(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("the pipeline tried to reach off the host: %r" % (args,))

    for name in ("run", "call", "check_call", "check_output", "Popen"):
        monkeypatch.setattr(subprocess, name, forbidden)
    import smtplib
    monkeypatch.setattr(smtplib, "SMTP", forbidden)
    monkeypatch.setattr(smtplib, "SMTP_SSL", forbidden)
    import http.client
    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    monkeypatch.setattr(http.client.HTTPSConnection, "request", forbidden)
    monkeypatch.setenv("SGPU_SWEEP_MAIL_DOMAIN", "example.edu")

    artifact = _artifact(tmp_path, [_observation(jobid="1"), _observation(jobid="2")])
    actions, notices = tmp_path / "actions", tmp_path / "notices"
    assert kill_jobs.main([artifact, "--out", str(actions)]) == 0
    decisions = sorted(actions.glob("kills_*.jsonl"))
    assert user_group.main([str(decisions[0]), "--out", str(actions),
                            "--batch", "2026-08-12T20:00:00Z"]) == 0
    grouping = sorted(actions.glob("usergroup_*.json"))
    assert email_user.main([str(grouping[0]), "--out", str(actions),
                            "--notices", str(notices)]) == 0


def test_every_recorded_status_is_planned_or_skipped(tmp_path, monkeypatch):
    monkeypatch.setenv("SGPU_SWEEP_MAIL_DOMAIN", "example.edu")
    artifact = _artifact(tmp_path, [_observation(jobid="1"),
                                    _observation(jobid="2", account="kempner_dev")])
    monkeypatch.setenv("SGPU_SWEEP_NEVER_KILL", "kempner_dev")
    actions, notices = tmp_path / "actions", tmp_path / "notices"
    assert kill_jobs.main([artifact, "--out", str(actions)]) == 0
    kills = sorted(actions.glob("kills_*.jsonl"))[0]
    assert user_group.main([str(kills), "--out", str(actions),
                            "--batch", "2026-08-12T20:00:00Z"]) == 0
    grouping = sorted(actions.glob("usergroup_*.json"))[0]
    assert email_user.main([str(grouping), "--out", str(actions),
                            "--notices", str(notices)]) == 0

    for pattern in ("kills_*.jsonl", "email_*.jsonl"):
        statuses = [json.loads(line)["status"] for path in actions.glob(pattern)
                    for line in path.read_text().splitlines()]
        assert statuses and set(statuses) <= {"planned", "skipped"}, (pattern, statuses)


NODES = frozenset(("n1", "n2", "n3", "n4"))


@pytest.fixture(autouse=True)
def _no_real_slurm(monkeypatch):
    monkeypatch.setattr(kill_jobs.disruption, "node_states",
                        lambda *a, **k: disruption.NodeStates({}, NODES, True))


def _now(jobid="100", user="alice", account="lab", partition="gpu", start=1_790_000_000,
         gpus=1, nodes=1, nodelist="n1", states=("RUNNING",), **extra):
    return scheduler.JobNow(jobid=jobid, states=tuple(states), user=user, account=account,
                            partition=partition, start=start, nodes=nodes,
                            nodelist=nodelist, gpus=gpus, **extra)


class _Scheduler:
    def __init__(self, *live, result=None, unanswered=False):
        self.live = None if unanswered else {job.jobid: job for job in live}
        self.result = result
        self.asked = []
        self.cancelled = []

    def jobs(self, jobids):
        wanted = list(jobids)
        self.asked.append(wanted)
        if self.live is None:
            return None
        return {j: self.live[j] for j in wanted if j in self.live}

    def cancel(self, job):
        self.cancelled.append(job.target)
        return self.result or scheduler.Cancelled(
            vocabulary.CONFIRMED, "canceled %s; now CANCELLED" % job.target)


def _fresh():
    """Evidence a re-measurement passed on, fresh for the rest of the test."""
    return Evidence(int(time.time()), 3600)


def _still_idle(record, labels):
    return _fresh()


def _execute(observations, slurm, **kw):
    kw.setdefault("spare", [])
    kw.setdefault("recheck", _still_idle)
    return kill_jobs.decide(observations, execute=True, scheduler=slurm, **kw)


def _problems(monkeypatch, problems=None, answered=True):
    monkeypatch.setattr(kill_jobs.disruption, "node_states",
                        lambda *a, **k: disruption.NodeStates(dict(problems or {}), NODES,
                                                              answered))


def test_a_configured_never_list_spares_a_job_every_check_would_cancel(tmp_path, monkeypatch):
    _config_gate(tmp_path, monkeypatch,
                 '[kill.only]\npartitions = ["gpu"]\n[kill.never]\nusers = ["alice"]\n')
    slurm = _Scheduler(_now())
    decisions = kill_jobs.decide([_observation()], execute=True, scheduler=slurm,
                                 recheck=_still_idle)
    assert decisions[0].status == vocabulary.SKIPPED
    assert "[kill.never]" in decisions[0].detail and slurm.cancelled == []


@pytest.mark.parametrize("text", [
    '[kill]\nnever_kill = "alice"\n[kill.only]\npartitions = ["gpu"]\n',
    '[kill.only]\npartitions = ["gpu"]\n[kill.never]\nusers = "alice"\n',
])
def test_a_never_list_written_as_a_string_stops_the_round_before_any_cancel(tmp_path,
                                                                           monkeypatch, text):
    _config_gate(tmp_path, monkeypatch, text)
    slurm = _Scheduler(_now())
    with pytest.raises(settings.ConfigError, match="must be a list"):
        kill_jobs.decide([_observation()], execute=True, scheduler=slurm,
                         recheck=_still_idle)
    assert slurm.asked == [] and slurm.cancelled == []


class _Proc:
    def __init__(self, returncode=0, stderr="", stdout=""):
        self.returncode, self.stderr, self.stdout = returncode, stderr, stdout


def _squeue_entry(state="RUNNING", jobid=100):
    return {"job_id": jobid, "job_state": [state], "user_name": "alice", "account": "lab",
            "partition": "gpu", "start_time": {"set": True, "number": 1_790_000_000},
            "node_count": {"set": True, "number": 1}, "nodes": "n1",
            "tres_alloc_str": "cpu=8,mem=64G,node=1,gres/gpu=1",
            "array_job_id": {"set": True, "number": 0},
            "array_task_id": {"set": False, "number": 0},
            "het_job_id": {"set": True, "number": 0}}


def test_a_dry_run_decision_is_planned_and_never_asks_slurm():
    slurm = _Scheduler(_now())
    decisions = kill_jobs.decide([_observation()], spare=[], scheduler=slurm)
    assert [(d.status, d.outcome) for d in decisions] == [("planned", "selected")]
    assert slurm.asked == [] and slurm.cancelled == []


def test_execute_runs_scancel_on_exactly_the_confirmed_jobs():
    slurm = _Scheduler(_now("1"), _now("2"))
    decisions = _execute([_observation(jobid="1", qualified=True),
                          _observation(jobid="2", qualified=False)], slurm)
    assert slurm.cancelled == ["1"]
    assert [(d.jobid, d.status, d.outcome) for d in decisions] == [("1", "done", "confirmed")]


def test_a_job_on_a_node_that_is_down_now_is_not_cancelled(monkeypatch):
    _problems(monkeypatch, {"n2": ["state down*"]})
    slurm = _Scheduler(_now("1", nodelist="n1"), _now("2", nodelist="n2"))
    decisions = _execute([_observation(jobid="1"), _observation(jobid="2")], slurm)
    assert [d.status for d in decisions] == ["done", "skipped"]
    assert "n2" in decisions[1].detail
    assert slurm.cancelled == ["1"]


def test_a_slurm_reason_on_the_node_protects_its_jobs(monkeypatch):
    _problems(monkeypatch, {"n2": ["reason: NHC: check_gpu failed"]})
    slurm = _Scheduler(_now("1", nodelist="n[1-2]", nodes=2))
    decision = _execute([_observation(jobid="1", nodes=2)], slurm)[0]
    assert decision.status == "skipped" and "NHC" in decision.detail
    assert slurm.cancelled == []


def test_a_node_the_sweep_flagged_protects_its_jobs_even_if_slurm_is_quiet():
    slurm = _Scheduler(_now("1", nodelist="n1"), _now("2", nodelist="n2"))
    decisions = _execute([_observation(jobid="1"), _observation(jobid="2")], slurm,
                         avoid={"n1": ["no GPU metrics"]})
    assert [d.status for d in decisions] == ["skipped", "done"]
    assert "no GPU metrics" in decisions[0].detail


def test_avoid_nodes_merges_slurm_problems_and_silent_nodes():
    got = kill_jobs.avoid_nodes({"problem_nodes": {"a": ["reason: x"]},
                                 "silent_nodes": ["a", "b"]})
    assert got == {"a": ["reason: x", "no GPU metrics"], "b": ["no GPU metrics"]}
    assert kill_jobs.avoid_nodes(None) == {}


def test_a_problem_node_past_the_200th_still_protects_its_jobs(monkeypatch):
    names = ["n%04d" % i for i in range(1100)]
    _node_answers(monkeypatch,
                  disruption.NodeStates({n: ["reason: NHC: XID 79"] for n in names[:201]},
                                        frozenset(names), True),
                  disruption.NodeStates({}, frozenset(names), True))
    monkeypatch.setattr(disruption, "run_capture", lambda *a, **k: None)
    health = disruption.snapshot("gpu", 3 * 3600, 60)
    assert (health["unhealthy_nodes_now"], health["nodes_now_total"]) == (201, 1100)
    assert 201 / 1100 < health_gate.HealthBounds().max_unhealthy_nodes_share
    slurm = _Scheduler(_now("1", nodelist=names[0]), _now("2", nodelist=names[200]))
    decisions = _execute([_observation(jobid="1"), _observation(jobid="2")], slurm,
                         avoid=kill_jobs.avoid_nodes(health))
    assert [d.status for d in decisions] == ["skipped", "skipped"]
    assert "%s (reason: NHC: XID 79)" % names[200] in decisions[1].detail
    assert slurm.cancelled == []


def test_unknown_node_state_cancels_nothing(monkeypatch):
    _problems(monkeypatch, answered=False)
    slurm = _Scheduler(_now("1"))
    decision = _execute([_observation(jobid="1")], slurm)[0]
    assert decision.status == "skipped" and "sinfo failed" in decision.detail
    assert slurm.cancelled == []


def _node_answers(monkeypatch, *answers):
    """Slurm's node state is ``answers`` in turn, the last from then on; returns the calls."""
    calls = []

    def node_states(partition, timeout, since=None):
        calls.append(partition)
        return answers[min(len(calls), len(answers)) - 1]

    monkeypatch.setattr(kill_jobs.disruption, "node_states", node_states)
    return calls


def test_a_node_that_fails_while_an_earlier_job_is_measured_protects_the_later_job(monkeypatch):
    problems = {}
    monkeypatch.setattr(kill_jobs.disruption, "node_states",
                        lambda *a, **k: disruption.NodeStates(dict(problems), NODES, True))

    def recheck(record, labels):
        if record["jobid"] == "1":
            problems["n2"] = ["state drain", "reason: NHC: XID 79"]
        return _fresh()

    slurm = _Scheduler(_now("1", nodelist="n1"), _now("2", nodelist="n2"))
    decisions = _execute([_observation(jobid="1"), _observation(jobid="2")], slurm,
                         recheck=recheck)
    assert [d.status for d in decisions] == ["done", "skipped"]
    assert "XID 79" in decisions[1].detail and slurm.cancelled == ["1"]


def test_node_state_is_read_once_for_the_round_and_again_before_each_cancellation(monkeypatch):
    calls = _node_answers(monkeypatch, disruption.NodeStates({}, NODES, True))
    slurm = _Scheduler(_now("1", nodelist="n1"), _now("2", nodelist="n2"))
    _execute([_observation(jobid="1"), _observation(jobid="2")], slurm)
    assert slurm.cancelled == ["1", "2"] and len(calls) == 3


def test_node_state_that_cannot_be_read_just_before_canceling_cancels_nothing(monkeypatch):
    _node_answers(monkeypatch, disruption.NodeStates({}, NODES, True),
                  disruption.NodeStates({}, NODES, False))
    slurm = _Scheduler(_now("1"))
    decision = _execute([_observation(jobid="1")], slurm)[0]
    assert decision.status == "skipped" and "just before canceling" in decision.detail
    assert slurm.cancelled == []


def test_a_job_on_a_node_sinfo_does_not_list_is_not_canceled():
    slurm = _Scheduler(_now("1", nodelist="n9"))
    decision = _execute([_observation(jobid="1")], slurm)[0]
    assert decision.status == "skipped" and "sinfo does not list n9" in decision.detail
    assert slurm.cancelled == []


class _Moving(_Scheduler):
    """squeue's answers are ``answers`` in turn, the last from then on."""

    def __init__(self, *answers):
        super().__init__()
        self.answers = answers

    def jobs(self, jobids):
        wanted = list(jobids)
        self.asked.append(wanted)
        job = self.answers[min(len(self.asked), len(self.answers)) - 1]
        return {j: job for j in wanted if j == job.jobid}


def test_a_job_slurm_places_elsewhere_after_the_re_measurement_is_not_canceled():
    slurm = _Moving(_now("1", nodelist="n1"), _now("1", nodelist="n2"))
    decision = _execute([_observation(jobid="1")], slurm)[0]
    assert decision.status == "skipped" and slurm.cancelled == []
    assert "on n1" in decision.detail and "on n2" in decision.detail


def test_a_change_in_the_gpus_slurm_lists_on_a_node_is_a_changed_allocation():
    slurm = _Moving(_now("1", gres_detail=("gpu:1(IDX:0)",)),
                    _now("1", gres_detail=("gpu:1(IDX:1)",)))
    decision = _execute([_observation(jobid="1")], slurm)[0]
    assert decision.status == "skipped" and "IDX:1" in decision.detail
    assert slurm.cancelled == []


def test_the_same_nodes_written_another_way_are_the_same_allocation():
    slurm = _Moving(_now("1", nodelist="n[1-2]", nodes=2), _now("1", nodelist="n2,n1", nodes=2))
    decision = _execute([_observation(jobid="1", nodes=2)], slurm)[0]
    assert decision.status == "done" and slurm.cancelled == ["1"]


def test_a_spared_job_is_never_passed_to_scancel():
    slurm = _Scheduler(_now(account="kempner_dev"))
    decisions = _execute([_observation(account="kempner_dev")], slurm, spare=["kempner_dev"])
    assert slurm.cancelled == [] and slurm.asked == []
    assert decisions[0].status == "skipped"


def test_an_exemption_is_applied_to_the_account_slurm_reports_now():
    slurm = _Scheduler(_now(account="kempner_dev"))
    decision = _execute([_observation(account="")], slurm, spare=["kempner_dev"])[0]
    assert decision.status == "skipped" and "kempner_dev" in decision.detail
    assert slurm.cancelled == []


def test_a_job_that_already_ended_is_skipped_and_never_cancelled():
    slurm = _Scheduler()
    decision = _execute([_observation()], slurm)[0]
    assert decision.status == "skipped"
    assert "no longer lists the job" in decision.detail
    assert slurm.cancelled == []


def test_what_it_cancelled_is_recorded():
    decision = _execute([_observation()], _Scheduler(_now()))[0]
    assert decision.detail == "canceled 100; now CANCELLED"
    assert decision.outcome == "confirmed"


def test_a_squeue_that_cannot_be_asked_now_blocks_the_kill():
    slurm = _Scheduler(unanswered=True)
    decision = _execute([_observation()], slurm)[0]
    assert decision.status == "skipped"
    assert decision.detail == ("the job's current state in Slurm is not known (squeue --json "
                               "failed or gave an answer that could not be read), so it was "
                               "not canceled")
    assert slurm.cancelled == []


def test_a_squeue_answer_with_an_unreadable_entry_blocks_the_kill_for_the_same_reason():
    calls = []
    decision = _execute([_observation()],
                        _recording_slurm([_squeue_entry(), {"job_state": ["RUNNING"]}], calls))[0]
    assert (decision.status, decision.detail) == ("skipped", kill_jobs.SLURM_UNKNOWN)
    assert [argv[0] for argv in calls] == ["squeue"]


@pytest.mark.parametrize("change,why", [
    (dict(states=("PENDING",)), "PENDING now, not RUNNING"),
    (dict(states=("RUNNING", "COMPLETING")), "RUNNING+COMPLETING now"),
    (dict(user="bob"), "belongs to 'bob' now"),
    (dict(partition="other"), "runs in partition 'other' now"),
    (dict(account="elsewhere"), "charged to 'elsewhere' now"),
    (dict(start=1_790_000_600), "requeued or restarted since"),
    (dict(gpus=2), "holds 2 GPU(s) now and held 1"),
    (dict(nodes=2), "spans 2 node(s) now and spanned 1"),
    (dict(het_job_id=99), "heterogeneous job 99"),
])
def test_a_job_that_is_not_the_one_observed_is_never_cancelled(change, why):
    slurm = _Scheduler(_now(**change))
    decision = _execute([_observation()], slurm)[0]
    assert decision.status == "skipped" and why in decision.detail
    assert slurm.cancelled == []


def test_an_observation_without_a_start_time_is_never_acted_on():
    observation = _observation()
    del observation["start_s"]
    slurm = _Scheduler(_now())
    decision = _execute([observation], slurm)[0]
    assert decision.status == "skipped"
    assert "does not record when the job started" in decision.detail
    assert slurm.cancelled == []


def test_without_a_live_re_measurement_nothing_is_cancelled():
    slurm = _Scheduler(_now())
    decision = _execute([_observation()], slurm, recheck=None)[0]
    assert decision.status == "skipped" and decision.detail == kill_jobs.NO_RECHECK
    assert slurm.cancelled == []


def test_a_job_that_became_active_since_the_observation_is_spared():
    slurm = _Scheduler(_now())
    decision = _execute([_observation()], slurm,
                        recheck=lambda record, labels: "re-measured, it is not idle")[0]
    assert decision.status == "skipped" and decision.detail == "re-measured, it is not idle"
    assert slurm.cancelled == []


def test_the_re_measurement_is_asked_about_the_labels_being_acted_on():
    asked = []
    slurm = _Scheduler(_now())
    _execute([_observation(gpu_qualified=True, qualified=False)], slurm,
             labels=["gpu-wasteful"], recheck=lambda record, labels: asked.append(labels))
    assert asked == [["gpu-wasteful"]]


def test_an_array_element_is_cancelled_by_its_array_index_and_not_the_whole_array():
    slurm = _Scheduler(_now("4242", array_job_id=4200, array_task_id=7))
    _execute([_observation(jobid="4242")], slurm)
    assert slurm.cancelled == ["4200_7"]


def _recording_slurm(entries, calls):
    """The real Scheduler on a runner that answers squeue with ``entries`` and runs nothing."""
    def run(argv, **kw):
        calls.append(list(argv))
        if argv[0] == "squeue":
            return _Proc(stdout=json.dumps({"jobs": entries}))
        if argv[0] == "scancel":
            return _Proc()
        raise AssertionError("ran %r" % (argv,))

    return scheduler.Scheduler(run=run, sleep=lambda s: None, attempts=1)


@pytest.mark.parametrize("over", [
    {"array_job_id": {"set": True, "number": 100}},
    {"array_job_id": {"set": True, "number": 0}, "array_task_id": {"set": True, "number": 9}},
], ids=["array-without-index", "index-without-array"])
def test_an_incomplete_array_identity_is_skipped_before_any_scancel(monkeypatch, over):
    _problems(monkeypatch)
    calls = []
    entry = dict(_squeue_entry(jobid=100), **over)
    decisions = _execute([_observation(jobid="100")], _recording_slurm([entry], calls))
    assert decisions[0].status == vocabulary.SKIPPED and "array" in decisions[0].detail
    assert [argv for argv in calls if argv[0] == "scancel"] == []


ELEMENT = {"array_job_id": {"set": True, "number": 4200},
           "array_task_id": {"set": True, "number": 7}}


@pytest.mark.parametrize("over", [
    dict(ELEMENT, array_task_id=7.9),
    dict(ELEMENT, array_task_id={"set": True, "number": 7.9}),
    dict(ELEMENT, array_job_id=4200.5),
    dict(ELEMENT, array_job_id={"set": True, "number": 4200.5}),
    {"het_job_id": 0.5},
    {"het_job_id": {"set": True, "number": 0.5}},
    {"job_id": 4242.9},
    {"job_id": {"set": True, "number": 4242.9}},
    {"start_time": {"set": True, "infinite": False, "number": 1_790_000_000.5}},
    {"start_time": {"set": True, "infinite": False, "number": float("inf")}},
    {"start_time": float("nan")},
    {"node_count": 1.5},
    {"node_count": {"set": True, "infinite": False, "number": float("inf")}},
], ids=["index", "wrapped-index", "array", "wrapped-array", "het", "wrapped-het", "job",
        "wrapped-job", "start-fraction", "start-infinity", "start-nan", "nodes-fraction",
        "nodes-infinity"])
def test_a_malformed_number_from_squeue_builds_no_scancel_and_ends_no_round(monkeypatch,
                                                                            over):
    _problems(monkeypatch)
    calls = []
    entry = dict(_squeue_entry(jobid=4242), **over)
    decided, = _execute([_observation(jobid="4242")], _recording_slurm([entry], calls))
    assert (decided.status, decided.outcome, decided.detail) == (
        vocabulary.SKIPPED, vocabulary.SKIPPED, kill_jobs.SLURM_UNKNOWN)
    assert [argv[0] for argv in calls] == ["squeue"]


@pytest.mark.parametrize("over", [
    dict(ELEMENT, array_task_id={"set": "false", "number": 7}),
    dict(ELEMENT, array_task_id={"set": True, "infinite": "false", "number": 7}),
    {"start_time": {"set": "true", "number": 1_790_000_000}},
    {"het_job_id": {"set": "false", "number": 0}},
    {"node_count": {"set": False, "number": "1"}},
    {"job_state": ["RUNNING", None]},
    {"job_state": ["RUNNING", ""]},
    {"job_state": ["RUNNING", 7]},
], ids=["index-set-text", "index-infinite-text", "start-set-text", "het-set-text",
        "nodes-unset-text", "state-null", "state-empty", "state-number"])
def test_a_garbled_flag_or_state_from_squeue_builds_no_scancel(monkeypatch, over):
    _problems(monkeypatch)
    calls = []
    entry = dict(_squeue_entry(jobid=4242), **over)
    decided, = _execute([_observation(jobid="4242")], _recording_slurm([entry], calls))
    assert (decided.status, decided.outcome, decided.detail) == (
        vocabulary.SKIPPED, vocabulary.SKIPPED, kill_jobs.SLURM_UNKNOWN)
    assert [argv[0] for argv in calls] == ["squeue"]


def test_the_element_that_kept_the_array_id_is_canceled_by_its_index(monkeypatch):
    _problems(monkeypatch)
    calls = []
    entry = dict(_squeue_entry(jobid=100), array_job_id={"set": True, "number": 100},
                 array_task_id={"set": True, "number": 9})
    _execute([_observation(jobid="100_9")], _recording_slurm([entry], calls))
    assert [argv[-1] for argv in calls if argv[0] == "scancel"] == ["100_9"]


def test_an_unreadable_squeue_answer_after_the_scancel_records_it_attempted_not_done():
    calls = []
    answers = iter([[_squeue_entry()], [_squeue_entry()], [{"job_state": ["RUNNING"]}]])

    def run(argv, **kw):
        calls.append(list(argv))
        if argv[0] == "squeue":
            return _Proc(stdout=json.dumps({"jobs": next(answers)}))
        if argv[0] == "scancel":
            return _Proc()
        raise AssertionError("ran %r" % (argv,))

    noted = []
    decided = _execute([_observation()], scheduler.Scheduler(run=run, sleep=lambda s: None,
                                                             attempts=1),
                       journal=noted.append)[0]
    assert [(d.status, d.outcome) for d in noted] == [("failed", "attempted")] * 2
    assert decided.detail == ("scancel 100 exited 0, but Slurm did not show the job canceled "
                              "(squeue's answer could not be read: entry 1 names no valid job id)")
    assert not decided.notifiable
    assert [argv[0] for argv in calls] == ["squeue", "squeue", "scancel", "squeue"]


START = 1_790_000_000


def _earlier(jobid="1", at="2026-11-07T10:00:00Z"):
    return {(jobid, START): (jobid, at)}


def test_a_job_run_an_earlier_scancel_may_have_canceled_is_never_sent_another():
    slurm = _Scheduler(_now("1"))
    decided = _execute([_observation(jobid="1")], slurm, attempted=_earlier())[0]
    assert (decided.status, decided.outcome) == ("skipped", "attempted")
    assert decided.detail.startswith("the scancel of 1 at 2026-11-07T10:00:00Z has no confirmed "
                                     "outcome (Slurm shows it RUNNING now), so it is not sent "
                                     "again")
    assert slurm.cancelled == []


def test_an_earlier_scancel_slurm_now_shows_took_effect_is_recorded_done_now():
    slurm = _Scheduler(_now("1", states=("CANCELLED", "COMPLETING")))
    decided = _execute([_observation(jobid="1")], slurm, attempted=_earlier())[0]
    assert (decided.status, decided.outcome, decided.source) == ("done", "confirmed", "")
    assert decided.start_s == START and decided.decided_at != "2026-11-07T10:00:00Z"
    assert "took effect: Slurm shows the job CANCELLED+COMPLETING" in decided.detail
    assert decided.notifiable and slurm.cancelled == []


@pytest.mark.parametrize("live,said", [
    ((), "(Slurm no longer lists it)"),
    ((_now("1", start=START + 600),), "Slurm shows another run of the job now"),
    ((_now("1", states=("CANCELLED",), start=START + 600),),
     "Slurm shows another run of the job now"),
], ids=["gone", "requeued", "later-run-canceled"])
def test_an_earlier_scancel_whose_run_slurm_cannot_show_stays_unknown(live, said):
    slurm = _Scheduler(*live)
    decided = _execute([_observation(jobid="1")], slurm, attempted=_earlier())[0]
    assert (decided.status, decided.outcome) == ("skipped", "attempted") and said in decided.detail
    assert slurm.cancelled == []


@pytest.mark.parametrize("attempted, live, said", [
    ({("90", START): ("90_3", "T0")},
     _now("90", array_job_id=90, array_task_id=4, states=("CANCELLED",)),
     "Slurm now gives job id 90 to 90_4, not to 90_3"),
    ({("1", START): ("1", "T0")}, _now("1", het_job_id=1, states=("CANCELLED",)),
     "Slurm now gives job id 1 to 1 in heterogeneous job 1, not to 1"),
    ({("1", 0): ("1", "T0")}, _now("1", states=("CANCELLED",)),
     "the earlier scancel does not record which run of the job it was sent to"),
], ids=["another-array-element", "heterogeneous-component", "start-not-recorded"])
def test_an_earlier_scancel_is_never_carried_to_another_run_with_the_same_start(attempted, live,
                                                                               said):
    slurm = _Scheduler(live)
    decided = _execute([_observation(jobid=live.jobid)], slurm, attempted=attempted)[0]
    assert (decided.status, decided.outcome) == ("skipped", "attempted")
    assert "(%s)" % said in decided.detail and not decided.notifiable
    assert slurm.cancelled == []


def test_an_earlier_scancel_of_an_array_element_is_carried_to_that_element():
    slurm = _Scheduler(_now("90", array_job_id=90, array_task_id=3, states=("CANCELLED",)))
    decided = _execute([_observation(jobid="90")], slurm,
                       attempted={("90", START): ("90_3", "T0")})[0]
    assert (decided.status, decided.outcome) == ("done", "confirmed")
    assert "the scancel of 90_3 at T0 took effect" in decided.detail and slurm.cancelled == []


def test_the_rows_of_a_scancel_of_an_array_element_record_its_exact_target():
    noted = []
    slurm = _Scheduler(_now("4242", array_job_id=4200, array_task_id=7))
    _execute([_observation(jobid="4242")], slurm, journal=noted.append)
    assert [(d.jobid, d.status, d.outcome, d.target) for d in noted] == [
        ("4242", "failed", "attempted", "4200_7"), ("4242", "done", "confirmed", "4200_7")]
    assert slurm.cancelled == ["4200_7"]


def _element(state="RUNNING"):
    return dict(_squeue_entry(state, jobid=4242), array_job_id={"set": True, "number": 4200},
                array_task_id={"set": True, "number": 7})


@pytest.mark.parametrize("state,settled", [
    ("RUNNING", ("skipped", "attempted")),
    ("CANCELLED", ("done", "confirmed")),
], ids=["still-running", "canceled"])
@pytest.mark.parametrize("first,then", [("4242", "4200_7"), ("4200_7", "4242")],
                         ids=["raw-then-element", "element-then-raw"])
@pytest.mark.parametrize("loaded", [False, True], ids=["unloaded", "loaded"])
def test_an_uncertain_scancel_of_an_array_element_is_found_under_either_of_its_ids(
        tmp_path, monkeypatch, loaded, first, then, state, settled):
    monkeypatch.setattr(kill_jobs.status_page, "live_block", lambda partition, bounds: None)
    store = str(tmp_path / "idle.sqlite3")
    where = {"store": store} if loaded else {}
    calls, again = [], []

    def round_(jobid, slurm):
        return kill_jobs.decide_records(
            [_observation(jobid=jobid)], _swept(), str(tmp_path), execute=True,
            skip_health=True, scheduler=slurm, recheck=_still_idle, **where)[1]

    written = round_(first, _recording_slurm([_element()], calls))
    assert [(row["status"], row["outcome"], row["target"])
            for row in records.read_jsonl(written)] == [("failed", "attempted", "4200_7")] * 2
    if loaded:
        db = load_store.connect(store)
        load_actions.load_file(db, written)
        db.close()
        os.rename(written, written + ".last")
    later = round_(then, _recording_slurm([_element(state)], again))
    assert [(row["jobid"], row["status"], row["outcome"], row["target"])
            for row in records.read_jsonl(later)] == [(then,) + settled + ("4200_7",)]
    assert [argv[-1] for argv in calls if argv[0] == "scancel"] == ["4200_7"]
    assert [argv for argv in again if argv[0] == "scancel"] == []


def test_an_earlier_scancel_when_squeue_cannot_answer_stays_unknown():
    slurm = _Scheduler(unanswered=True)
    decided = _execute([_observation(jobid="1")], slurm, attempted=_earlier())[0]
    assert (decided.status, decided.outcome) == ("skipped", "attempted")


def test_a_dry_round_keeps_an_earlier_scancels_unknown_outcome_and_plans_nothing():
    decided = kill_jobs.decide([_observation(jobid="1")], spare=[], attempted=_earlier())[0]
    assert (decided.status, decided.outcome) == ("skipped", "attempted")
    assert not decided.notifiable


def test_a_blocked_round_keeps_an_earlier_scancels_unknown_outcome():
    decided = kill_jobs.decide([_observation(jobid="1")], spare=[], execute=True,
                               blocked="health gate refused", attempted=_earlier())[0]
    assert (decided.status, decided.outcome) == ("skipped", "attempted")
    assert "this round would not cancel it: health gate refused" in decided.detail


def test_an_earlier_scancel_of_another_run_of_the_job_does_not_hold_this_one():
    slurm = _Scheduler(_now("1"))
    _execute([_observation(jobid="1")], slurm, attempted={("1", START - 86400): ("1", "T0")})
    assert slurm.cancelled == ["1"]


def test_a_job_held_back_by_an_earlier_scancel_does_not_count_toward_the_cap():
    slurm = _Scheduler(_now("1"), _now("2"))
    _execute([_observation(jobid="1"), _observation(jobid="2")], slurm, max_kills=1,
             attempted=_earlier("1"))
    assert slurm.cancelled == ["2"]


def _kill_row(jobid, status, outcome, decided_at, attempt=""):
    job = {"jobid": jobid, "start_s": START, "partition": "gpu", "user": "alice", "run_id": "R1"}
    return dict(decision.for_job(job, decision.KILL, status, "", decided_at,
                                 outcome=outcome).to_dict(), attempt=attempt)


def _rows_file(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return str(path)


def test_unresolved_reads_the_store_then_the_decision_files_not_loaded(tmp_path, empty_store):
    load_actions.load_file(empty_store, _rows_file(
        tmp_path / "loaded.jsonl", _kill_row("1", "failed", "attempted", "T1"),
        _kill_row("2", "done", "confirmed", "T1"), _kill_row("7", "failed", "attempted", "T1"),
        _kill_row("8", "failed", "attempted", "T1", "a8"),
        _kill_row("9", "failed", "attempted", "T1", "a9")))
    actions = tmp_path / "actions"
    actions.mkdir()
    _rows_file(actions / "kills_gpu_a.jsonl",
               _kill_row("3", "failed", "attempted", "T2", "a3"),
               _kill_row("4", "failed", "attempted", "T2", "a4"),
               _kill_row("4", "failed", "failed", "T2", "a4"),
               _kill_row("5", "failed", "attempted", "T2"),
               _kill_row("5", "done", "confirmed", "T2"))
    _rows_file(actions / "kills_gpu_b.jsonl", _kill_row("3", "skipped", "skipped", "T3"),
               _kill_row("7", "done", "confirmed", "T3"),
               _kill_row("8", "failed", "failed", "T1", "a8"),
               _kill_row("9", "planned", "selected", "T1"))
    _rows_file(actions / "kills_gpu_c.jsonl.last", _kill_row("6", "failed", "attempted", "T0"))
    found = kill_jobs.unresolved(str(tmp_path / "idle.sqlite3"), str(actions))
    assert found == {("1", START): ("1", "T1"), ("3", START): ("3", "T2"),
                     ("9", START): ("9", "T1")}


def test_unresolved_reads_a_store_written_before_attempt_ids(tmp_path):
    import sqlite3

    path = tmp_path / "old.sqlite3"
    old = sqlite3.connect(str(path))
    old.execute("CREATE TABLE job_actions (jobid TEXT, start_s INTEGER, action TEXT, status TEXT,"
                " decided_at TEXT, target TEXT, outcome TEXT)")
    old.executemany("INSERT INTO job_actions VALUES (?, ?, 'kill', 'failed', 'T1', '',"
                    " 'attempted')", [("1", START), ("2", START)])
    old.commit()
    old.close()
    _rows_file(tmp_path / "kills_gpu_a.jsonl", _kill_row("1", "failed", "failed", "T1", "a1"),
               _kill_row("2", "done", "confirmed", "T2"))
    assert kill_jobs.unresolved(str(path), str(tmp_path)) == {("1", START): ("1", "T1")}


@pytest.mark.parametrize("settled_in", ["store", "file"])
def test_unresolved_names_an_array_element_by_its_raw_id_and_its_target(tmp_path, empty_store,
                                                                       settled_in):
    store, actions = str(tmp_path / "idle.sqlite3"), tmp_path / "actions"
    actions.mkdir()
    load_actions.load_file(empty_store, _rows_file(
        tmp_path / "first.jsonl",
        dict(_kill_row("4242", "failed", "attempted", "T1", "a1"), target="4200_7")))
    assert kill_jobs.unresolved(store, str(actions)) == {("4242", START): ("4200_7", "T1"),
                                                         ("4200_7", START): ("4200_7", "T1")}
    done = dict(_kill_row("4200_7", "done", "confirmed", "T2"), target="4200_7")
    if settled_in == "store":
        load_actions.load_file(empty_store, _rows_file(tmp_path / "second.jsonl", done))
    else:
        _rows_file(actions / "kills_gpu_a.jsonl", done)
    assert kill_jobs.unresolved(store, str(actions)) == {}


def test_unresolved_without_a_store_reads_the_decision_files_alone(tmp_path):
    _rows_file(tmp_path / "kills_gpu_a.jsonl", _kill_row("3", "failed", "attempted", "T2"))
    assert kill_jobs.unresolved(str(tmp_path / "none.sqlite3"), str(tmp_path)) == {
        ("3", START): ("3", "T2")}


@pytest.mark.parametrize("answer", [
    _kill_row("1", "done", "confirmed", "T1", "a1"), _kill_row("1", "done", "confirmed", "T2"),
    _kill_row("1", "skipped", "skipped", "T1", "a1"), _kill_row("1", "failed", "failed", "T1", "a1"),
], ids=["confirmed", "confirmed-by-a-later-round", "refused", "failed"])
@pytest.mark.parametrize("answer_first", [True, False], ids=["answer-first", "intent-first"])
@pytest.mark.parametrize("stored", [True, False], ids=["stored", "unloaded"])
def test_an_answered_scancel_settles_its_intent_in_either_read_order(
        tmp_path, empty_store, answer, answer_first, stored):
    intent = _kill_row("1", "failed", "attempted", "T1", "a1")
    first, then = (answer, intent) if answer_first else (intent, answer)
    actions = tmp_path / "actions"
    actions.mkdir()
    if stored:
        load_actions.load_file(empty_store, _rows_file(tmp_path / "loaded.jsonl", first))
    else:
        _rows_file(actions / "kills_gpu_a.jsonl", first)
    _rows_file(actions / "kills_gpu_b.jsonl", then)
    assert kill_jobs.unresolved(str(tmp_path / "idle.sqlite3"), str(actions)) == {}


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_an_open_attempt_stays_open_in_any_read_order(tmp_path, order):
    rows = [_kill_row("1", "failed", "attempted", "T1", "a1"),
            _kill_row("1", "failed", "failed", "T1", "a1"),
            _kill_row("1", "failed", "attempted", "T2", "a2")]
    _rows_file(tmp_path / "kills_gpu_a.jsonl", *[rows[at] for at in order])
    assert kill_jobs.unresolved("", str(tmp_path)) == {("1", START): ("1", "T2")}


@pytest.mark.parametrize("kept_in,start", [
    ("decision-file", float("inf")), ("decision-file", float("nan")), ("decision-file", "x"),
    ("store", float("inf")), ("store", "x"),
], ids=["file-infinity", "file-nan", "file-text", "store-infinity", "store-text"])
def test_an_earlier_scancel_whose_start_cannot_be_read_holds_the_job_and_ends_no_round(
        tmp_path, monkeypatch, empty_store, kept_in, start):
    monkeypatch.setattr(kill_jobs.status_page, "live_block", lambda partition, bounds: None)
    store, actions = str(tmp_path / "idle.sqlite3"), tmp_path / "actions"
    actions.mkdir()
    attempt = _kill_row("1", "failed", "attempted", "T1")
    if kept_in == "store":
        load_actions.load_file(empty_store, _rows_file(tmp_path / "loaded.jsonl", attempt))
        empty_store.execute("UPDATE job_actions SET start_s = ?", (start,))
        empty_store.commit()
    else:
        _rows_file(actions / "kills_gpu_a.jsonl", dict(attempt, start_s=start))
    assert kill_jobs.unresolved(store, str(actions)) == {("1", 0): ("1", "T1")}
    slurm = _Scheduler(_now("1"))
    status, written = kill_jobs.decide_records(
        [_observation(jobid="1")], _swept(), str(actions), execute=True, skip_health=True,
        scheduler=slurm, recheck=_still_idle, store=store)
    assert status == 0 and slurm.cancelled == []
    assert [(row["status"], row["outcome"], row["detail"])
            for row in records.read_jsonl(written)] == [
        ("skipped", "attempted", "%s; %s" % (kill_jobs.GATE_SKIPPED, kill_jobs.UNRESOLVED % (
            "the scancel of 1 at T1", " (the earlier scancel does not record which run of the "
                                      "job it was sent to)")))]


@pytest.mark.parametrize("field,value,said", [
    ("start_s", float("inf"), "the observation was of a start at inf"),
    ("start_s", float("nan"), "the observation was of a start at nan"),
    ("start_s", START + 0.5, "the observation was of a start at %s" % (START + 0.5)),
    ("gpus_alloc", 1.5, "holds 1 GPU(s) now and held 0 when observed"),
    ("nodes", float("inf"), "spans 1 node(s) now and spanned 0 when observed"),
], ids=["start-infinity", "start-nan", "start-fraction", "gpus-fraction", "nodes-infinity"])
def test_an_observation_whose_numbers_cannot_be_read_is_skipped_and_ends_no_round(field, value,
                                                                                  said):
    slurm = _Scheduler(_now("1"))
    decided, = _execute([dict(_observation(jobid="1"), **{field: value})], slurm)
    assert (decided.status, decided.outcome) == ("skipped", "skipped") and said in decided.detail
    assert slurm.cancelled == []


@pytest.mark.parametrize("loaded", [False, True], ids=["unloaded", "loaded"])
def test_replaying_an_observation_after_an_unknown_outcome_sends_one_scancel(
        tmp_path, monkeypatch, loaded):
    monkeypatch.setattr(kill_jobs.status_page, "live_block", lambda partition, bounds: None)
    store = str(tmp_path / "idle.sqlite3")
    where = {"store": store} if loaded else {}
    unknown = scheduler.Cancelled(vocabulary.ATTEMPTED, "scancel 1 exited 0, but Slurm did not "
                                                        "show the job canceled (now RUNNING)")
    first = _Scheduler(_now("1"), result=unknown)
    _status, written = kill_jobs.decide_records(
        [_observation(jobid="1")], _swept(), str(tmp_path), execute=True, skip_health=True,
        scheduler=first, recheck=_still_idle, **where)
    if loaded:
        db = load_store.connect(store)
        load_actions.load_file(db, written)
        db.close()
        os.rename(written, written + ".last")
    second = _Scheduler(_now("1"))
    _status, again = kill_jobs.decide_records(
        [_observation(jobid="1")], _swept(), str(tmp_path), execute=True, skip_health=True,
        scheduler=second, recheck=_still_idle, **where)
    assert first.cancelled == ["1"] and second.cancelled == []
    assert [(row["status"], row["outcome"]) for row in records.read_jsonl(again)] == [
        ("skipped", "attempted")]


@pytest.mark.parametrize("code,said", [
    (-9, "scancel 1 was stopped by signal 9 before it answered"),
    (137, "scancel 1 exited 137, which a wrapper reports when signal 9 stops the program"),
    (143, "scancel 1 exited 143, which a wrapper reports when signal 15 stops the program"),
], ids=["signal", "wrapped-kill", "wrapped-term"])
@pytest.mark.parametrize("loaded", [False, True], ids=["unloaded", "loaded"])
def test_a_scancel_killed_after_it_was_submitted_is_never_sent_again(tmp_path, monkeypatch,
                                                                      loaded, code, said):
    monkeypatch.setattr(kill_jobs.status_page, "live_block", lambda partition, bounds: None)
    store = str(tmp_path / "idle.sqlite3")
    where = {"store": store} if loaded else {}
    calls = []

    def run(argv, **kw):
        calls.append(list(argv))
        if argv[0] == "squeue":
            return _Proc(stdout=json.dumps({"jobs": [_squeue_entry(jobid=1)]}))
        if argv[0] == "scancel":
            return _Proc(code)
        raise AssertionError("ran %r" % (argv,))

    def round_():
        return kill_jobs.decide_records(
            [_observation(jobid="1")], _swept(), str(tmp_path), execute=True, skip_health=True,
            scheduler=scheduler.Scheduler(run=run, sleep=lambda s: None, attempts=1),
            recheck=_still_idle, **where)

    _status, written = round_()
    rows = records.read_jsonl(written)
    if loaded:
        db = load_store.connect(store)
        load_actions.load_file(db, written)
        db.close()
        os.rename(written, written + ".last")
    _status, again = round_()
    assert [argv[0] for argv in calls].count("scancel") == 1
    assert [(row["status"], row["outcome"]) for row in rows] == [("failed", "attempted")] * 2
    assert said in rows[-1]["detail"]
    assert [(row["status"], row["outcome"]) for row in records.read_jsonl(again)] == [
        ("skipped", "attempted")]


def test_earlier_cancellations_that_cannot_be_read_cancel_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(kill_jobs.status_page, "live_block", lambda partition, bounds: None)
    store = tmp_path / "idle.sqlite3"
    store.write_text("not a database")
    slurm = _Scheduler(_now("1"))
    _status, written = kill_jobs.decide_records(
        [_observation(jobid="1")], _swept(), str(tmp_path), execute=True, skip_health=True,
        scheduler=slurm, recheck=_still_idle, store=str(store))
    row = records.read_jsonl(written)[0]
    assert row["status"] == "skipped" and "earlier cancellations could not be read" in row["detail"]
    assert slurm.cancelled == []


def _attempted_earlier(out_dir, store=None):
    """Job 1 was sent a scancel whose outcome is unknown. With ``store``, its record is loaded
    there; otherwise it waits in ``out_dir``, a decision file not loaded yet."""
    unknown = scheduler.Cancelled(vocabulary.ATTEMPTED, "scancel 1 exited 0, but Slurm did not "
                                                        "show the job canceled (now RUNNING)")
    first = _Scheduler(_now("1"), result=unknown)
    where = {"store": str(store)} if store else {}
    _status, written = kill_jobs.decide_records(
        [_observation(jobid="1")], _swept(), str(out_dir), execute=True, skip_health=True,
        scheduler=first, recheck=_still_idle, **where)
    assert first.cancelled == ["1"]
    if store:
        db = load_store.connect(str(store))
        load_actions.load_file(db, written)
        db.close()
        os.rename(written, written + ".last")


def _decided_again(out_dir, store=None):
    slurm = _Scheduler(_now("1"))
    where = {"store": str(store)} if store else {}
    _status, written = kill_jobs.decide_records(
        [_observation(jobid="1")], _swept(), str(out_dir), execute=True, skip_health=True,
        scheduler=slurm, recheck=_still_idle, **where)
    return slurm, records.read_jsonl(written)


UNREAD = "earlier cancellations could not be read"


def test_a_store_that_cannot_be_looked_up_is_not_taken_for_none(tmp_path, monkeypatch,
                                                                 stat_fails):
    monkeypatch.setattr(kill_jobs.status_page, "live_block", lambda partition, bounds: None)
    store = tmp_path / "idle.sqlite3"
    _attempted_earlier(tmp_path, store)
    stat_fails(store)
    slurm, rows = _decided_again(tmp_path, store)
    assert slurm.cancelled == []
    assert [(row["status"], row["outcome"]) for row in rows] == [("skipped", "skipped")]
    assert UNREAD in rows[0]["detail"] and "Input/output error" in rows[0]["detail"]


def test_a_store_behind_a_directory_that_cannot_be_searched_cancels_nothing(
        tmp_path, monkeypatch, unsearchable):
    monkeypatch.setattr(kill_jobs.status_page, "live_block", lambda partition, bounds: None)
    locked = tmp_path / "locked"
    locked.mkdir()
    actions = tmp_path / "actions"
    _attempted_earlier(actions, locked / "idle.sqlite3")
    unsearchable(locked)
    slurm, rows = _decided_again(actions, locked / "idle.sqlite3")
    assert slurm.cancelled == []
    assert UNREAD in rows[0]["detail"] and "Permission denied" in rows[0]["detail"]


def test_decision_files_that_cannot_be_listed_are_not_taken_for_none(tmp_path, monkeypatch,
                                                                     scandir_fails):
    monkeypatch.setattr(kill_jobs.status_page, "live_block", lambda partition, bounds: None)
    _attempted_earlier(tmp_path)
    scandir_fails(tmp_path)
    slurm, rows = _decided_again(tmp_path)
    assert slurm.cancelled == []
    assert [(row["status"], row["outcome"]) for row in rows] == [("skipped", "skipped")]
    assert UNREAD in rows[0]["detail"] and "Permission denied" in rows[0]["detail"]


def test_a_missing_store_and_decision_directory_hold_no_earlier_cancellation(tmp_path):
    assert kill_jobs.unresolved(str(tmp_path / "none.sqlite3"), str(tmp_path / "none")) == {}


def _older_store(path, columns, rows, table="job_actions"):
    import sqlite3

    old = sqlite3.connect(str(path))
    old.execute("CREATE TABLE %s (%s)" % (table, ", ".join(columns)))
    old.executemany("INSERT INTO %s VALUES (%s)" % (table, ", ".join("?" * len(columns))), rows)
    old.commit()
    old.close()
    return str(path)


@pytest.mark.parametrize("lacking", ["start_s", "target", "outcome"])
def test_a_store_whose_actions_lack_a_history_column_cancels_nothing(tmp_path, monkeypatch,
                                                                     lacking):
    monkeypatch.setattr(kill_jobs.status_page, "live_block", lambda partition, bounds: None)
    attempt = {"jobid": "1", "start_s": START, "action": "kill", "status": "failed",
               "decided_at": "T1", "target": "1", "outcome": "attempted"}
    kept = [name for name in attempt if name != lacking]
    store = _older_store(tmp_path / "old.sqlite3", kept, [[attempt[name] for name in kept]])
    actions = tmp_path / "actions"
    actions.mkdir()
    slurm = _Scheduler(_now("1"))
    status, written = kill_jobs.decide_records(
        [_observation(jobid="1")], _swept(), str(actions), execute=True, skip_health=True,
        scheduler=slurm, recheck=_still_idle, store=store)
    assert slurm.cancelled == [] and status == 0
    row, = records.read_jsonl(written)
    assert (row["status"], row["outcome"]) == ("skipped", "skipped")
    assert "earlier cancellations could not be read (ValueError: %s)" % (
        kill_jobs.OLDER_STORE % lacking) in row["detail"]


def test_a_store_without_an_actions_table_holds_no_earlier_scancel(tmp_path, monkeypatch):
    monkeypatch.setattr(kill_jobs.status_page, "live_block", lambda partition, bounds: None)
    store = _older_store(tmp_path / "new.sqlite3", ["run_id"], [["R1"]], table="sweep_runs")
    assert kill_jobs.unresolved(store, str(tmp_path)) == {}
    slurm = _Scheduler(_now("1"))
    status, _written = kill_jobs.decide_records(
        [_observation(jobid="1")], _swept(), str(tmp_path), execute=True, skip_health=True,
        scheduler=slurm, recheck=_still_idle, store=store)
    assert (status, slurm.cancelled) == (0, ["1"])


@pytest.mark.parametrize("broken", [False, True], ids=["forced", "not-forced"])
def test_a_scancel_goes_out_only_once_its_decision_file_and_new_directories_are_on_disk(
        tmp_path, monkeypatch, fsyncs, broken):
    monkeypatch.setattr(kill_jobs.status_page, "live_block", lambda partition, bounds: None)
    out = tmp_path / "out" / "actions"
    seen = []

    class Slurm(_Scheduler):
        def cancel(self, job):
            seen.append(all(fsyncs.of(path) in fsyncs for path in (tmp_path, out.parent, out)))
            return super().cancel(job)

    fsyncs.fail_directories = broken
    status, _written = kill_jobs.decide_records(
        [_observation(jobid="1")], _swept(), str(out), execute=True, skip_health=True,
        scheduler=Slurm(_now("1")), recheck=_still_idle, store=str(tmp_path / "none.sqlite3"))
    assert (status, seen) == ((1, []) if broken else (0, [True]))


@pytest.mark.parametrize("broken", [False, True], ids=["forced", "not-forced"])
def test_a_notice_goes_out_only_once_its_records_file_and_new_directories_are_on_disk(
        tmp_path, monkeypatch, fsyncs, broken):
    out = tmp_path / "out" / "actions"
    seen = []

    def send(message, execute=False):
        seen.append(all(fsyncs.of(path) in fsyncs for path in (tmp_path, out.parent, out)))
        return "done", ""

    monkeypatch.setattr(email_user, "send", send)
    fsyncs.fail_directories = broken
    grouped = user_group.group(kill_jobs.decide([_observation(jobid="1")], spare=[]), "B1")
    with pytest.raises(OSError) if broken else contextlib.nullcontext():
        email_user.send_recorded(grouped, {"alice": "a@x"}, str(tmp_path / "notices"), str(out),
                                 mode=settings.EXECUTE)
    assert seen == ([] if broken else [True])


def test_email_users_never_trusts_a_records_directory_whose_name_missed_the_disk(
        tmp_path, monkeypatch):
    monkeypatch.setenv("SGPU_SWEEP_BASE", str(tmp_path / "base"))
    (tmp_path / "base").mkdir()
    sent = []
    monkeypatch.setattr(email_user, "send", lambda message, execute=False:
                        sent.append(message["To"]) or ("done", ""))
    grouping = _grouping_file(tmp_path, "2026-08-12T20:00:00Z")
    fresh = tmp_path / "fresh"
    args = dataclasses.replace(_email_args(tmp_path, grouping, execute=True),
                               out=str(fresh / "out" / "actions"))
    parent = os.stat(tmp_path)
    real = os.fsync

    def failing(fd):
        found = os.fstat(fd)
        if (found.st_dev, found.st_ino) == (parent.st_dev, parent.st_ino):
            raise OSError(errno.EIO, "Input/output error")
        real(fd)

    monkeypatch.setattr(os, "fsync", failing)
    for _ in range(2):
        with pytest.raises(OSError):
            email_user.run_from(args)
    assert sent == [], "a notice went out although its record may not survive a crash"
    assert not fresh.exists(), "a directory whose name is not on disk was kept"


def test_a_cancel_that_cannot_be_confirmed_is_a_failure_and_says_it_was_attempted():
    slurm = _Scheduler(_now(), result=scheduler.Cancelled(
        vocabulary.ATTEMPTED, "scancel 100 exited 0, but the job was not seen to leave RUNNING"))
    decision = _execute([_observation()], slurm)[0]
    assert (decision.status, decision.outcome) == ("failed", "attempted")


def test_a_failed_scancel_is_recorded_with_what_slurm_said():
    def run(argv, **kw):
        if argv[0] == "scancel":
            return _Proc(1, stderr="scancel: error: Kill job error on job id 100: "
                                   "Access/permission denied")
        return _Proc(0, stdout=json.dumps({"jobs": [_squeue_entry()]}))

    real = scheduler.Scheduler(run=run, sleep=lambda s: None)
    decision = _execute([_observation()], real)[0]
    assert (decision.status, decision.outcome) == ("failed", "failed")
    assert "permission denied" in decision.detail.lower()


def test_scancel_being_missing_is_recorded_rather_than_crashing():
    def run(argv, **kw):
        if argv[0] == "scancel":
            raise OSError("No such file or directory: 'scancel'")
        return _Proc(0, stdout=json.dumps({"jobs": [_squeue_entry()]}))

    decision = _execute([_observation()], scheduler.Scheduler(run=run, sleep=lambda s: None))[0]
    assert decision.status == "failed" and "scancel" in decision.detail


def test_the_real_scancel_carries_every_filter_the_decision_was_made_under():
    calls = []
    states = iter(["RUNNING", "RUNNING", "CANCELLED"])

    def run(argv, **kw):
        calls.append(argv)
        if argv[0] == "scancel":
            return _Proc(0)
        return _Proc(0, stdout=json.dumps({"jobs": [_squeue_entry(state=next(states))]}))

    decision = _execute([_observation()], scheduler.Scheduler(run=run, sleep=lambda s: None))[0]
    assert ["scancel", "--state=RUNNING", "--partition=gpu", "--user=alice", "--account=lab",
            "100"] in calls
    assert (decision.status, decision.outcome) == ("done", "confirmed")


def test_another_run_of_the_job_shown_cancelled_after_the_scancel_is_not_a_confirmed_cancel():
    answers = iter([_squeue_entry(), _squeue_entry(),
                    dict(_squeue_entry(state="CANCELLED"),
                         start_time={"set": True, "number": START + 600})])

    def run(argv, **kw):
        if argv[0] == "scancel":
            return _Proc(0)
        return _Proc(0, stdout=json.dumps({"jobs": [next(answers)]}))

    decision = _execute([_observation()], scheduler.Scheduler(run=run, sleep=lambda s: None))[0]
    assert (decision.status, decision.outcome) == ("failed", "attempted")
    assert "another run of job 100" in decision.detail


def test_the_cap_refuses_the_round_rather_than_killing_the_first_n():
    slurm = _Scheduler(*[_now(str(i)) for i in range(25)])
    many = [_observation(jobid=str(i)) for i in range(25)]
    with pytest.raises(kill_jobs.TooMany):
        _execute(many, slurm, max_kills=20)
    assert slurm.asked == [] and slurm.cancelled == [], (
        "the cap must be checked before anything is asked or canceled")


def test_the_cap_does_not_apply_to_a_dry_run():
    many = [_observation(jobid=str(i)) for i in range(25)]
    assert len(kill_jobs.decide(many, spare=[], max_kills=20)) == 25


def test_a_refused_round_writes_no_decision_file(tmp_path, capsys, monkeypatch):
    artifact = _swept_beside(_artifact(tmp_path, [_observation(jobid=str(i)) for i in range(25)]))
    out = tmp_path / "actions"
    assert kill_jobs.run([artifact], str(out), execute=True, max_kills=20,
                         skip_health=True) == 1
    assert not out.exists() or list(out.glob("kills_*.jsonl")) == []
    assert "refused" in capsys.readouterr().err


def test_a_round_that_skipped_the_gate_says_so_in_every_decision(tmp_path, monkeypatch):
    from sgpu.sweep import decision, status_page
    seen = {}

    def decided(records, **kwargs):
        seen.update(kwargs)
        one = decision.for_job(records[0], decision.KILL, "done", "canceled 100",
                               "2026-09-01T00:00:00Z")
        kwargs["journal"](one)
        return [one]

    monkeypatch.setattr(kill_jobs, "decide", decided)
    monkeypatch.setattr(status_page, "live_block", lambda partition, bounds: None)
    status, written = kill_jobs.decide_records([_observation()], _swept(), str(tmp_path),
                                               execute=True, skip_health=True)
    assert status == 0 and seen["blocked"] is None
    rows = [json.loads(line) for line in pathlib.Path(written).read_text().splitlines()]
    assert rows[0]["detail"] == kill_jobs.GATE_SKIPPED + "; canceled 100"


def test_skipping_the_health_gate_needs_execute(tmp_path, capsys):
    artifact = _artifact(tmp_path, [_observation(jobid="1")])
    args = kill_jobs.KillJobsArgs(artifacts=(artifact,), out=str(tmp_path / "actions"),
                                  skip_health=True)
    assert kill_jobs.run_from(args) == 2
    assert "--execute was not given" in capsys.readouterr().err
    assert not (tmp_path / "actions").exists()


def _standalone(tmp_path, monkeypatch, plan_error="", verdict=None):
    """``kill-jobs --execute`` on its own, with Slurm and the live re-measurement faked."""
    from sgpu.scope.errors import ScopeError
    from sgpu.sweep import sweep

    rechecked = []

    def recheck_plan(config_path=None):
        if plan_error:
            raise ScopeError(plan_error)
        return "prepared"

    def recheck(record, labels, plan):
        rechecked.append((record["jobid"], plan))
        return verdict or _fresh()

    monkeypatch.setattr(sweep, "recheck_plan", recheck_plan)
    monkeypatch.setattr(sweep, "recheck", recheck)
    monkeypatch.setenv("SGPU_SWEEP_BASE", str(tmp_path / "base"))
    monkeypatch.setattr(kill_jobs.status_page, "live_block", lambda partition, bounds: None)
    slurm = _Scheduler(_now("1"))
    monkeypatch.setattr(kill_jobs, "Scheduler", lambda: slurm)
    argv = ["kill-jobs", _swept_beside(_artifact(tmp_path, [_observation(jobid="1")])),
            "--out", str(tmp_path / "actions"), "--execute", "--skip-health-gate"]
    return argv, slurm, rechecked


def _decided(tmp_path):
    return [json.loads(line) for path in sorted((tmp_path / "actions").glob("kills_*.jsonl"))
            for line in path.read_text().splitlines()]


def test_standalone_execute_cancels_only_after_its_own_live_re_measurement(tmp_path,
                                                                           monkeypatch):
    argv, slurm, rechecked = _standalone(tmp_path, monkeypatch)
    assert cli.invoke(argv) == 0
    assert rechecked == [("1", "prepared")] and slurm.cancelled == ["1"]
    assert [row["status"] for row in _decided(tmp_path)] == ["failed", "done"]


def test_standalone_execute_while_another_round_holds_the_lock_cancels_nothing(
        tmp_path, monkeypatch, capsys):
    argv, slurm, rechecked = _standalone(tmp_path, monkeypatch)
    with settings.round_lock(str(tmp_path / "base")):
        assert cli.invoke(argv) == 2
    assert "another round holds" in capsys.readouterr().err
    assert slurm.asked == [] and slurm.cancelled == [] and rechecked == []
    assert not (tmp_path / "actions").exists()


@pytest.mark.parametrize("plan_error, verdict, why", [
    ("no Prometheus endpoint configured", None,
     "could not prepare a live re-measurement (no Prometheus endpoint configured)"),
    ("", "Prometheus did not answer the re-measurement",
     "Prometheus did not answer the re-measurement"),
], ids=["no-plan", "no-answer"])
def test_standalone_execute_whose_re_measurement_fails_cancels_nothing(
        tmp_path, monkeypatch, plan_error, verdict, why):
    argv, slurm, _rechecked = _standalone(tmp_path, monkeypatch, plan_error, verdict)
    assert cli.invoke(argv) == 0
    rows = _decided(tmp_path)
    assert slurm.cancelled == []
    assert [(row["status"], row["outcome"]) for row in rows] == [("skipped", "skipped")]
    assert why in rows[0]["detail"]


def test_execute_hands_the_message_to_sendmail(monkeypatch, tmp_path):
    monkeypatch.setenv("SGPU_SWEEP_MAIL_TRANSPORT", "sendmail")
    seen = {}
    def fake(cmd, **kw):
        seen["cmd"], seen["input"] = cmd, kw.get("input", b"")
        return _Proc()
    monkeypatch.setattr(email_user.subprocess, "run", fake)
    grouped = user_group.group(kill_jobs.decide([_observation()], spare=[]), batch="B1")
    records = email_user.notify(grouped, {"alice": "alice@example.edu"}, str(tmp_path),
                                mode=settings.EXECUTE)
    assert seen["cmd"][1:] == ["-t", "-oi"]
    assert b"alice@example.edu" in seen["input"]
    assert records[0].status == "done"


def test_a_failed_send_is_recorded_per_job_and_does_not_raise(monkeypatch, tmp_path):
    monkeypatch.setenv("SGPU_SWEEP_MAIL_TRANSPORT", "sendmail")
    monkeypatch.setattr(email_user.subprocess, "run",
                        lambda cmd, **kw: _Proc(1, stderr=b"550 no such user"))
    decisions = kill_jobs.decide([_observation(jobid="1"), _observation(jobid="2")],
                                 spare=[])
    grouped = user_group.group(decisions, batch="B1")
    records = email_user.notify(grouped, {"alice": "a@x"}, str(tmp_path),
                                mode=settings.EXECUTE)
    assert [r.status for r in records] == ["failed", "failed"]
    assert "550" in records[0].detail


@pytest.mark.parametrize("answer,outcome,said", [
    (subprocess.TimeoutExpired("sendmail", 120), "unknown", "did not finish within 120s"),
    (_Proc(-9), "unknown", "stopped by signal 9"),
    (_Proc(137), "unknown", "exited 137, which a wrapper reports when signal 9 stops the program"),
    (_Proc(143), "unknown", "exited 143, which a wrapper reports when signal 15 stops the program"),
    (_Proc(124), "unknown", "exited 124, which timeout(1) reports when its time limit stops"),
    (_Proc(75), "unknown", "exited 75, which sendmail returns for a message it could not send at "
                           "once but queued"),
    (OSError("no such file"), "", "could not be run"),
])
def test_a_sendmail_that_may_have_queued_the_notice_leaves_it_unknown(monkeypatch, tmp_path,
                                                                     answer, outcome, said):
    monkeypatch.setenv("SGPU_SWEEP_MAIL_TRANSPORT", "sendmail")

    def run(cmd, **kw):
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(email_user.subprocess, "run", run)
    grouped = user_group.group(kill_jobs.decide([_observation()], spare=[]), batch="B1")
    journal = []
    records = email_user.notify(grouped, {"alice": "a@x"}, str(tmp_path),
                                mode=settings.EXECUTE, journal=journal.append)
    assert [(r.status, r.outcome) for r in records] == [("failed", outcome)]
    assert said in records[0].detail
    assert [(one.status, one.outcome) for one in journal] == [
        ("failed", "sending"), ("failed", outcome)]


@pytest.mark.parametrize("code", [1, 67, 78, 127, 255])
def test_a_sendmail_that_says_it_did_not_take_the_notice_leaves_it_failed(monkeypatch, tmp_path,
                                                                           code):
    monkeypatch.setenv("SGPU_SWEEP_MAIL_TRANSPORT", "sendmail")
    monkeypatch.setattr(email_user.subprocess, "run", lambda cmd, **kw: _Proc(code))
    grouped = user_group.group(kill_jobs.decide([_observation()], spare=[]), batch="B1")
    records = email_user.notify(grouped, {"alice": "a@x"}, str(tmp_path),
                                mode=settings.EXECUTE)
    assert [(r.status, r.outcome, r.detail) for r in records] == [
        ("failed", "", "/usr/sbin/sendmail exited %d" % code)]


def test_a_notice_stopped_while_with_the_transport_is_recorded_as_sending(
        monkeypatch, tmp_path, empty_store):
    handed = []

    def taken_then_stopped(message, execute=False):
        handed.append(message["To"])
        raise settings.Terminated("stopped by signal 15")

    monkeypatch.setattr(email_user, "send", taken_then_stopped)
    batch = "2026-08-12T23:00:00Z"
    decisions = kill_jobs.decide([_observation(jobid="1"), _observation(jobid="2")], spare=[])
    actions = str(tmp_path / "actions")
    with pytest.raises(settings.Terminated):
        email_user.send_recorded(user_group.group(decisions, batch), {"alice": "a@x"},
                                 str(tmp_path / "notices"), actions, mode=settings.EXECUTE)
    written = email_user.sent_before(actions, batch)
    rows = records.read_jsonl(written)
    assert handed == ["a@x"]
    assert [(row["jobid"], row["status"], row["outcome"]) for row in rows] == [
        ("1", "failed", "sending"), ("2", "failed", "sending")]
    assert rows[0]["detail"] == email_user.WITH_THE_TRANSPORT
    load_actions.load_file(empty_store, written)
    from sgpu.sweep import query
    asked = [(one.jobid, one.user, one.start_s) for one in decisions]
    assert query.notified(empty_store, asked) == set(asked)


def test_a_transport_that_raises_settles_its_notice_as_unknown_and_ends_the_batch(
        monkeypatch, tmp_path, empty_store):
    handed = []

    def broken(message, execute=False):
        handed.append(message["To"])
        raise RuntimeError("the transport broke")

    monkeypatch.setattr(email_user, "send", broken)
    batch = "2026-08-12T23:00:00Z"
    decisions = kill_jobs.decide([_observation(jobid="1"), _observation(jobid="2"),
                                  _observation(jobid="3", user="bob")], spare=[])
    actions = str(tmp_path / "actions")
    with pytest.raises(RuntimeError, match="the transport broke"):
        email_user.send_recorded(user_group.group(decisions, batch),
                                 {"alice": "a@x", "bob": "b@x"},
                                 str(tmp_path / "notices"), actions, mode=settings.EXECUTE)
    rows = records.read_jsonl(email_user.sent_before(actions, batch))
    assert handed == ["a@x"]
    assert [(row["jobid"], row["status"], row["outcome"]) for row in rows] == [
        ("1", "failed", "sending"), ("2", "failed", "sending"),
        ("1", "failed", "unknown"), ("2", "failed", "unknown")]
    assert len({row["attempt"] for row in rows}) == 1
    assert "RuntimeError" in rows[-1]["detail"]
    load_actions.load_file(empty_store, email_user.sent_before(actions, batch))
    assert sorted(outcome for (outcome,) in empty_store.execute(
        "SELECT outcome FROM job_actions")) == ["unknown", "unknown"]
    from sgpu.sweep import query
    asked = [(one.jobid, one.user, one.start_s) for one in decisions]
    assert query.notified(empty_store, asked) == set(asked[:2])


def test_a_test_send_records_no_sending_row_and_leaves_an_unknown_one_owed(monkeypatch,
                                                                           tmp_path):
    monkeypatch.setenv(email_user.TEST_EMAIL_ENV, "me@example.edu")
    monkeypatch.setattr(email_user, "send",
                        lambda message, execute=False: (vocabulary.UNKNOWN, "no answer"))
    grouped = user_group.group(kill_jobs.decide([_observation()], spare=[]), batch="B1")
    journal = []
    email_user.notify(grouped, {"alice": "a@x"}, str(tmp_path), mode=settings.TEST,
                      journal=journal.append)
    assert [(one.status, one.outcome, one.detail) for one in journal] == [
        ("failed", "", "no answer")]


def test_the_redirect_sends_elsewhere_but_records_the_real_address(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setenv("SGPU_SWEEP_MAIL_TRANSPORT", "sendmail")
    monkeypatch.setattr(email_user.subprocess, "run",
                        lambda cmd, **kw: seen.update(input=kw.get("input", b"")) or _Proc())
    monkeypatch.setenv(email_user.TEST_EMAIL_ENV, "me@example.edu")
    grouped = user_group.group(kill_jobs.decide([_observation()], spare=[]), batch="B1")
    records = email_user.notify(grouped, {"alice": "alice@example.edu"}, str(tmp_path),
                                mode=settings.EXECUTE)
    assert b"To: me@example.edu" in seen["input"]
    assert b"X-Waste-Sweep-Would-Go-To: alice@example.edu" in seen["input"]
    assert records[0].target == "alice@example.edu"
    assert "redirected" in records[0].detail


def _oauth(monkeypatch, secret="s3cret-value", frm="cluster@example.edu"):
    oauth_mail.forget_tokens()
    monkeypatch.setenv("SGPU_SWEEP_MAIL_TRANSPORT", "oauth")
    monkeypatch.setenv("SGPU_SWEEP_MAIL_FROM", frm)
    monkeypatch.setenv(oauth_mail.TENANT_ENV, "tenant-1")
    monkeypatch.setenv(oauth_mail.CLIENT_ENV, "client-1")
    monkeypatch.setenv(oauth_mail.SECRET_ENV, secret)


class _Reply:
    def __init__(self, status=202, body=""):
        self.status, self._body = status, body

    def read(self, size=-1):
        body = self._body.encode()
        return body if size < 0 else body[:size]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _token_carrying(roles):
    payload = base64.urlsafe_b64encode(json.dumps({"roles": roles}).encode())
    return "eyJhbGciOiJub25lIn0.%s.signature" % payload.decode().rstrip("=")


def _graph(monkeypatch, posted=None, on_send=None, on_token=None, roles=None):
    granted = _token_carrying(roles) if roles is not None else "eyJheader.body"
    token_reply = json.dumps({"access_token": granted, "expires_in": 3600})

    def fake(request, timeout=None, context=None):
        assert timeout, "every request must be bounded: a blocked node hangs otherwise"
        assert context is not None, "every request must name a trust store; see tls_context"
        if posted is not None:
            posted.append(request)
        for_token = "oauth2/v2.0/token" in request.full_url
        hook = on_token if for_token else on_send
        if isinstance(hook, Exception):
            raise hook
        return hook or (_Reply(200, token_reply) if for_token else _Reply(202))

    monkeypatch.setattr(oauth_mail.urllib.request, "urlopen", fake)
    return posted


def _refused(code, body):
    return urllib.error.HTTPError("https://graph.microsoft.com/v1.0/users/x/sendMail",
                                  code, "refused", {}, io.BytesIO(body.encode()))


def _notice(address="alice@example.edu", batch="B1"):
    return email_user.compose(
        {"user": "alice", "jobs": 1, "partitions": [
            {"partition": "gpu", "jobs": [{"jobid": "1", "name": "train",
                                           "summary": "never ran"}]}]},
        address, batch)


def test_the_default_transport_reaches_nothing_without_execute(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("resolved a transport before checking --execute")
    monkeypatch.setattr(oauth_mail.urllib.request, "urlopen", forbidden)
    _oauth(monkeypatch)
    assert email_user.send(_notice()) == ("planned", "")


def test_a_notice_reaches_graph_as_html_from_the_configured_mailbox(monkeypatch):
    _oauth(monkeypatch)
    posted = _graph(monkeypatch, posted=[])
    assert email_user.send(_notice(), execute=True) == ("done", "")

    body = json.loads(posted[-1].data)
    assert posted[-1].full_url.endswith("/v1.0/users/cluster@example.edu/sendMail")
    assert posted[-1].headers["Authorization"] == "Bearer eyJheader.body"
    assert posted[-1].headers["Content-type"] == "application/json"
    assert body["message"]["body"]["contentType"] == "HTML", (
        "Graph renders what it is given, and a proportional font turns the padded plain "
        "table back into the zig-zag the HTML part exists to stop")
    assert body["message"]["from"]["emailAddress"]["address"] == "cluster@example.edu"
    assert [r["emailAddress"]["address"] for r in body["message"]["toRecipients"]] == \
        ["alice@example.edu"]
    assert body["saveToSentItems"] is False
    assert "idle GPU job" in body["message"]["subject"]
    assert "never ran" in body["message"]["body"]["content"]


def test_a_message_with_no_html_part_still_reaches_graph_as_text(monkeypatch):
    from email.message import EmailMessage

    _oauth(monkeypatch)
    posted = _graph(monkeypatch, posted=[])
    plain = EmailMessage()
    plain["To"] = "alice@example.edu"
    plain["Subject"] = "flat"
    plain.set_content("no html here")
    assert email_user.send(plain, execute=True) == ("done", "")

    body = json.loads(posted[-1].data)
    assert body["message"]["body"]["contentType"] == "Text"
    assert "no html here" in body["message"]["body"]["content"]


def test_the_forensic_headers_survive_the_transport(monkeypatch):
    _oauth(monkeypatch)
    posted = _graph(monkeypatch, posted=[])
    assert email_user.send(_notice(batch="2026-08-21T10:00:00Z"), execute=True)[0] == "done"
    headers = {h["name"]: h["value"]
               for h in json.loads(posted[-1].data)["message"]["internetMessageHeaders"]}
    assert headers["X-Waste-Sweep-Batch"] == "2026-08-21T10:00:00Z"


def test_an_expired_client_secret_is_reported_as_the_instruction_it_is(monkeypatch):
    _oauth(monkeypatch)
    _graph(monkeypatch, on_token=_refused(401, json.dumps({
        "error": "invalid_client",
        "error_description": "AADSTS7000222: The provided client secret keys for app "
                             "'1de6' are expired.\r\nTrace ID: abc\r\nTimestamp: now"})))
    status, detail = email_user.send(_notice(), execute=True)
    assert status == "failed"
    assert "AADSTS7000222" in detail and "are expired" in detail
    assert "Trace ID" not in detail


def test_a_refused_send_names_what_graph_said(monkeypatch):
    _oauth(monkeypatch)
    _graph(monkeypatch, on_send=_refused(403, json.dumps({
        "error": {"code": "ErrorAccessDenied",
                  "message": "Access to OData is disabled."}})))
    status, detail = email_user.send(_notice(), execute=True)
    assert status == "failed"
    assert "Access to OData is disabled." in detail


def test_the_client_secret_never_reaches_a_detail_that_gets_recorded(monkeypatch):
    _oauth(monkeypatch, secret="AbC~verySecret123")
    _graph(monkeypatch, on_token=_refused(400, json.dumps({
        "error_description": "bad client_secret=AbC~verySecret123 for app"})))
    status, detail = email_user.send(_notice(), execute=True)
    assert status == "failed"
    assert "AbC~verySecret123" not in detail
    assert "***" in detail


def test_a_bearer_token_never_reaches_a_detail_either(monkeypatch):
    _oauth(monkeypatch)
    _graph(monkeypatch, on_send=_refused(401, "Bearer eyJrealtoken.abc is expired"))
    detail = email_user.send(_notice(), execute=True)[1]
    assert "eyJrealtoken" not in detail


def test_one_token_serves_a_whole_round_of_notices(monkeypatch, tmp_path):
    _oauth(monkeypatch)
    posted = _graph(monkeypatch, posted=[])
    decisions = kill_jobs.decide([_observation(jobid="1", user="alice"),
                                  _observation(jobid="2", user="bob"),
                                  _observation(jobid="3", user="carol")], spare=[])
    grouped = user_group.group(decisions, batch="B1")
    records = email_user.notify(grouped, {"alice": "a@x.edu", "bob": "b@x.edu",
                                          "carol": "c@x.edu"}, str(tmp_path), mode=settings.EXECUTE)
    assert [r.status for r in records] == ["done", "done", "done"]
    calls = [r.full_url.rsplit("/", 1)[-1] for r in posted]
    assert calls.count("token") == 1 and calls.count("sendMail") == 3


def test_a_blocked_endpoint_fails_with_the_host_it_could_not_reach(monkeypatch):
    _oauth(monkeypatch)
    _graph(monkeypatch, on_token=urllib.error.URLError("timed out"))
    status, detail = email_user.send(_notice(), execute=True)
    assert status == "failed"
    assert "login.microsoftonline.com" in detail and "could not be reached" in detail


def test_a_send_whose_answer_was_lost_is_unknown_because_graph_may_have_taken_it(monkeypatch):
    _oauth(monkeypatch)
    _graph(monkeypatch, on_send=TimeoutError("The read operation timed out"))
    status, detail = email_user.send(_notice(), execute=True)
    assert status == "unknown"
    assert "graph.microsoft.com had the request and gave no answer" in detail


@pytest.mark.parametrize("lost", [
    urllib.error.URLError(TimeoutError("The write operation timed out")),
    urllib.error.URLError(ConnectionResetError(errno.ECONNRESET, "Connection reset by peer")),
    urllib.error.URLError(BrokenPipeError(errno.EPIPE, "Broken pipe")),
    urllib.error.URLError("timed out"),
], ids=["write-timeout", "reset", "broken-pipe", "no-cause"])
def test_a_send_that_failed_on_its_way_out_is_unknown_because_graph_may_have_taken_it(
        monkeypatch, lost):
    _oauth(monkeypatch)
    _graph(monkeypatch, on_send=lost)
    status, detail = email_user.send(_notice(), execute=True)
    assert status == "unknown"
    assert "graph.microsoft.com may have had the request" in detail


@pytest.mark.parametrize("hook,lost", [
    ("on_token", ConnectionResetError("reset by peer")),
    ("on_token", urllib.error.URLError(TimeoutError("The write operation timed out"))),
    ("on_send", urllib.error.URLError(ConnectionRefusedError(errno.ECONNREFUSED,
                                                             "Connection refused"))),
    ("on_send", urllib.error.URLError(socket.gaierror(socket.EAI_NONAME,
                                                      "Name or service not known"))),
    ("on_send", urllib.error.URLError(OSError(errno.ENETUNREACH, "Network is unreachable"))),
    ("on_send", urllib.error.URLError(OSError(errno.EHOSTUNREACH, "No route to host"))),
], ids=["token-reset", "token-timeout", "refused", "no-name", "no-network", "no-route"])
def test_a_request_that_never_went_out_or_only_asked_for_a_token_is_a_failure(monkeypatch,
                                                                              hook, lost):
    _oauth(monkeypatch)
    _graph(monkeypatch, **{hook: lost})
    status, detail = email_user.send(_notice(), execute=True)
    assert status == "failed"
    assert ("login.microsoftonline.com" if hook == "on_token"
            else "graph.microsoft.com could not be reached") in detail


class _CutOff(_Reply):
    def read(self):
        raise http.client.IncompleteRead(b"{", 40)


@pytest.mark.parametrize("answer", [
    _refused(500, '{"error": {"message": "internal error"}}'),
    _refused(503, '{"error": {"message": "service unavailable"}}'),
    _refused(504, "Gateway Timeout"),
    _Reply(200, '{"ok": true}'),
    _Reply(201),
    _Reply(204),
    http.client.BadStatusLine("HTTP/1.1 2O2 Accepted"),
    http.client.IncompleteRead(b"", 10),
    http.client.LineTooLong("header line"),
], ids=["500", "503", "504", "200", "201", "204", "bad-status-line", "incomplete-read",
        "line-too-long"])
def test_a_send_whose_answer_leaves_it_open_is_unknown(monkeypatch, answer):
    _oauth(monkeypatch)
    _graph(monkeypatch, on_send=answer)
    status, detail = email_user.send(_notice(), execute=True)
    assert status == "unknown"
    assert "graph.microsoft.com may have taken the request" in detail


@pytest.mark.parametrize("answer", [_Reply(202, "not json"), _CutOff(202)],
                         ids=["not-json", "cut-off"])
def test_a_send_graph_accepted_is_done_whatever_the_rest_of_its_answer(monkeypatch, answer):
    _oauth(monkeypatch)
    _graph(monkeypatch, on_send=answer)
    assert email_user.send(_notice(), execute=True) == ("done", "")


@pytest.mark.parametrize("code", [400, 404, 413, 429])
def test_a_send_graph_refused_outright_is_a_failure(monkeypatch, code):
    _oauth(monkeypatch)
    _graph(monkeypatch, on_send=_refused(code, '{"error": {"message": "refused"}}'))
    status, detail = email_user.send(_notice(), execute=True)
    assert status == "failed" and "HTTP %d: refused" % code in detail


@pytest.mark.parametrize("answer", [
    _refused(503, '{"error": "temporarily_unavailable"}'),
    http.client.BadStatusLine("garbage"),
    _Reply(200, "not json"),
    _Reply(204),
], ids=["503", "bad-status-line", "not-json", "no-content"])
def test_a_token_request_that_goes_wrong_is_a_failure_since_no_mail_went_out(monkeypatch,
                                                                             answer):
    _oauth(monkeypatch)
    posted = _graph(monkeypatch, posted=[], on_token=answer)
    assert email_user.send(_notice(), execute=True)[0] == "failed"
    assert [request.full_url.rsplit("/", 1)[-1] for request in posted] == ["token"]


_DEEP = "[" * 100000


@pytest.mark.parametrize("body", [
    "[1]", "{}", "null", '"eyJx.y"', "3600", _DEEP,
    json.dumps({"access_token": 5}),
    json.dumps({"access_token": ""}),
    json.dumps({"access_token": ["eyJx.y"]}),
    json.dumps({"access_token": "eyJx.y\r\nX-Sent: yes"}),
    json.dumps({"access_token": "eyJx.y", "token_type": "mac"}),
    json.dumps({"access_token": "eyJx.y", "token_type": ["Bearer"]}),
    json.dumps({"access_token": "eyJx.y", "expires_in": "bad"}),
    json.dumps({"access_token": "eyJx.y", "expires_in": True}),
    json.dumps({"access_token": "eyJx.y", "expires_in": [3600]}),
    json.dumps({"access_token": "eyJx.y", "expires_in": float("nan")}),
    json.dumps({"access_token": "eyJx.y", "expires_in": float("inf")}),
    json.dumps({"access_token": "eyJx.y", "expires_in": 3600.5}),
    json.dumps({"access_token": "eyJx.y", "expires_in": 0}),
    json.dumps({"access_token": "eyJx.y", "expires_in": -60}),
    json.dumps({"access_token": "eyJx.y", "expires_in": "0"}),
    json.dumps({"access_token": "eyJx.y", "expires_in": "-60"}),
    json.dumps({"access_token": "eyJx.y", "expires_in": "3600.5"}),
    json.dumps({"access_token": "eyJx.y", "expires_in": " 3600"}),
    json.dumps({"access_token": "eyJx.y", "expires_in": ""}),
    json.dumps({"access_token": "eyJx.y",
                "expires_in": "".join(map(chr, (0xFF13, 0xFF16, 0xFF10, 0xFF10)))}),
], ids=["list", "empty", "null", "string", "number", "deep", "token-number", "token-empty",
        "token-list", "token-header", "type-mac", "type-list", "lifetime-word",
        "lifetime-bool", "lifetime-list", "lifetime-nan", "lifetime-inf", "lifetime-fraction",
        "lifetime-zero", "lifetime-negative", "lifetime-text-zero", "lifetime-text-negative",
        "lifetime-text-fraction", "lifetime-text-space", "lifetime-text-empty",
        "lifetime-text-wide-digits"])
def test_a_token_answer_of_the_wrong_shape_fails_the_send_and_is_never_kept(monkeypatch,
                                                                            tmp_path, body):
    _oauth(monkeypatch)
    cache = tmp_path / "token.json"
    monkeypatch.setenv(email_user.CACHE_ENV, str(cache))
    posted = _graph(monkeypatch, posted=[], on_token=_Reply(200, body))
    status, detail = email_user.send(_notice(), execute=True)
    assert status == "failed"
    assert [request.full_url.rsplit("/", 1)[-1] for request in posted] == ["token"]
    assert body not in detail and "eyJx" not in detail and "s3cret" not in detail
    assert not cache.exists() and not oauth_mail._TOKENS


@pytest.mark.parametrize("answer,lifetime", [
    ({"token_type": "Bearer", "expires_in": 3599, "ext_expires_in": 3599,
      "access_token": "eyJ0eXAi.eyJhdWQi.c2ln-_"}, 3599),
    ({"access_token": "eyJx.y+/~==", "token_type": "bearer", "expires_in": 86400.0}, 86400),
    ({"access_token": "eyJx.y"}, 3600),
    ({"access_token": "eyJx.y", "expires_in": None}, 3600),
    ({"access_token": "eyJx.y", "expires_in": "3599"}, 3599),
    ({"access_token": "eyJx.y", "expires_in": "0003599"}, 3599),
    ({"access_token": "eyJx.y", "expires_in": 172800}, 86400),
    ({"access_token": "eyJx.y", "expires_in": 10 ** 30}, 86400),
    ({"access_token": "eyJx.y", "expires_in": 1e30}, 86400),
    ({"access_token": "eyJx.y", "expires_in": "172800"}, 86400),
    ({"access_token": "eyJx.y", "expires_in": "9" * 5000}, 86400),
], ids=["microsoft", "lower-case-type", "no-lifetime", "null-lifetime", "text", "text-zeros",
        "long", "huge", "huge-float", "text-long", "text-huge"])
def test_a_token_answer_of_the_right_shape_is_used_and_kept_for_its_lifetime(
        monkeypatch, tmp_path, answer, lifetime):
    _oauth(monkeypatch)
    cache = tmp_path / "token.json"
    monkeypatch.setenv(email_user.CACHE_ENV, str(cache))
    posted = _graph(monkeypatch, posted=[], on_token=_Reply(200, json.dumps(answer)))
    before = time.time()
    assert email_user.send(_notice(), execute=True) == ("done", "")
    assert posted[-1].headers["Authorization"] == "Bearer %s" % answer["access_token"]
    kept = json.loads(cache.read_text())["expires_at"]
    assert before + lifetime - 60 <= kept <= time.time() + lifetime - 60


def test_a_wrong_shape_token_answer_settles_each_notice_as_failed_and_still_owed(
        monkeypatch, tmp_path, empty_store):
    _oauth(monkeypatch)
    _graph(monkeypatch, on_token=_Reply(200, '{"access_token": "eyJx.y", "expires_in": "bad"}'))
    batch = "2026-08-12T23:00:00Z"
    decisions = kill_jobs.decide([_observation(jobid="1", user="alice"),
                                  _observation(jobid="2", user="bob")], spare=[])
    out, written = email_user.send_recorded(
        user_group.group(decisions, batch), {"alice": "a@x.edu", "bob": "b@x.edu"},
        str(tmp_path / "notices"), str(tmp_path / "actions"), mode=settings.EXECUTE)
    assert [(one.status, one.outcome) for one in out] == [("failed", ""), ("failed", "")]
    rows = records.read_jsonl(written)
    assert [(row["jobid"], row["status"], row["outcome"]) for row in rows] == [
        ("1", "failed", "sending"), ("1", "failed", ""),
        ("2", "failed", "sending"), ("2", "failed", "")]
    load_actions.load_file(empty_store, written)
    from sgpu.sweep import query
    asked = [(one.jobid, one.user, one.start_s) for one in decisions]
    assert query.notified(empty_store, asked) == set()


@pytest.mark.parametrize("hook", ["on_token", "on_send"])
@pytest.mark.parametrize("body,said", [
    (_DEEP[:60000], "HTTP 400: [[["),
    (json.dumps({"error": {"message": {"text": "x"}, "code": "ErrorInvalidRecipients"}}),
     "HTTP 400: ErrorInvalidRecipients"),
    (json.dumps({"error_description": ["AADSTS1"], "error": "invalid_request"}),
     "HTTP 400: invalid_request"),
], ids=["deep", "message-object", "description-list"])
def test_an_error_answer_of_any_shape_is_a_failure_that_names_what_it_can(monkeypatch, hook,
                                                                          body, said):
    _oauth(monkeypatch)
    _graph(monkeypatch, **{hook: _refused(400, body)})
    status, detail = email_user.send(_notice(), execute=True)
    assert status == "failed" and detail.startswith(said)


class _Endless(_Reply):
    """A token answer whose body never ends, so only a read with a limit returns."""

    def read(self, size=-1):
        assert size >= 0, "the token answer was read without a limit"
        return b"{" + b" " * (size - 1)


def test_a_token_answer_too_large_to_keep_fails_without_being_read_whole(monkeypatch):
    _oauth(monkeypatch)
    posted = _graph(monkeypatch, posted=[], on_token=_Endless(200))
    status, detail = email_user.send(_notice(), execute=True)
    assert status == "failed" and "larger than %d bytes" % oauth_mail.ANSWER_MAX in detail
    assert [request.full_url.rsplit("/", 1)[-1] for request in posted] == ["token"]


@pytest.mark.parametrize("extra,status", [(0, "done"), (1, "failed")], ids=["at-limit", "over"])
def test_a_token_answer_is_used_up_to_the_size_limit_and_refused_past_it(monkeypatch, extra,
                                                                        status):
    _oauth(monkeypatch)
    head, tail = '{"access_token": "eyJx.y", "pad": "', '"}'
    body = head + "a" * (oauth_mail.ANSWER_MAX - len(head) - len(tail) + extra) + tail
    _graph(monkeypatch, on_token=_Reply(200, body))
    assert email_user.send(_notice(), execute=True)[0] == status


class _EndlessError:
    """The body of an error answer that never ends."""

    def read(self, size=-1):
        assert size >= 0, "an error answer was read without a limit"
        return b"x" * size

    def close(self):
        pass


@pytest.mark.parametrize("hook", ["on_token", "on_send"])
def test_an_error_answer_whose_body_never_ends_is_read_only_up_to_its_limit(monkeypatch, hook):
    _oauth(monkeypatch)
    _graph(monkeypatch, **{hook: urllib.error.HTTPError(
        "https://graph.microsoft.com/v1.0/users/x/sendMail", 400, "refused", {},
        _EndlessError())})
    status, detail = email_user.send(_notice(), execute=True)
    assert status == "failed" and detail.startswith("HTTP 400: xxx")


def test_an_unreadable_answer_leaves_each_notice_unknown_and_the_round_going(monkeypatch,
                                                                            tmp_path):
    _oauth(monkeypatch)
    _graph(monkeypatch, on_send=http.client.BadStatusLine("garbage"))
    grouped = user_group.group(kill_jobs.decide([_observation(jobid="1", user="alice"),
                                                 _observation(jobid="2", user="bob")],
                                                spare=[]), "B1")
    records_out = email_user.notify(grouped, {"alice": "a@x.edu", "bob": "b@x.edu"},
                                    str(tmp_path), mode=settings.EXECUTE)
    assert sorted((one.user, one.status, one.outcome) for one in records_out) == [
        ("alice", "failed", "unknown"), ("bob", "failed", "unknown")]


def test_a_message_with_no_address_is_a_failure_rather_than_a_send(monkeypatch):
    _oauth(monkeypatch)
    _graph(monkeypatch)
    message = _notice()
    del message["To"]
    assert email_user.send(message, execute=True) == ("failed", "the message has no To address")


def _config_gate(tmp_path, monkeypatch, text):
    path = tmp_path / "gate.toml"
    path.write_text(text)
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(path))
    settings._CONFIG_CACHE.clear()
    return path


def _recipients(tmp_path, **addresses):
    path = tmp_path / "recipients.toml"
    path.write_text("".join('%s = "%s"\n' % kv for kv in addresses.items()))
    return path


def test_a_test_run_sends_every_notice_to_the_one_address(monkeypatch, tmp_path, capsys):
    _oauth(monkeypatch)
    monkeypatch.setenv(email_user.TEST_EMAIL_ENV, "me@example.edu")
    posted = _graph(monkeypatch, posted=[])
    decisions = kill_jobs.decide([_observation(jobid="1", user="alice"),
                                  _observation(jobid="2", user="bob")], spare=[])
    grouped = user_group.group(decisions, batch="B1")
    grouping = tmp_path / "usergroup.json"
    grouping.write_text(json.dumps(grouped))

    code = email_user.run_from(email_user.EmailUsersArgs(
        grouping=str(grouping), out=str(tmp_path), notices=str(tmp_path),
        recipients=str(_recipients(tmp_path, alice="alice@example.edu",
                                   bob="bob@example.edu")),
        test=True))

    assert code == 0
    sent = [json.loads(r.data)["message"] for r in posted
            if "sendMail" in r.full_url]
    assert len(sent) == 2, "one notice per user, both of them sent"
    for body in sent:
        assert [r["emailAddress"]["address"] for r in body["toRecipients"]] == \
            ["me@example.edu"], "every one of them, to the one address"
    assert "--test; mail will be sent to me@example.edu and nobody else" \
        in capsys.readouterr().err


def test_a_test_send_does_not_spend_the_users_notice(tmp_path, monkeypatch):
    _oauth(monkeypatch)
    monkeypatch.setenv(email_user.TEST_EMAIL_ENV, "me@example.edu")
    _graph(monkeypatch)
    grouped = user_group.group(kill_jobs.decide([_observation()], spare=[]), batch="B1")

    records = email_user.notify(grouped, {"alice": "alice@example.edu"}, str(tmp_path),
                                mode=settings.TEST)

    assert records[0].status == vocabulary.PLANNED, "a test must not consume the notice"
    assert "test:" in records[0].detail and "me@example.edu" in records[0].detail
    assert records[0].target == "alice@example.edu", "still the address the policy chose"


def test_an_execute_send_does_spend_it(tmp_path, monkeypatch):
    _oauth(monkeypatch)
    monkeypatch.delenv(email_user.TEST_EMAIL_ENV, raising=False)
    _graph(monkeypatch)
    grouped = user_group.group(kill_jobs.decide([_observation()], spare=[]), batch="B1")

    records = email_user.notify(grouped, {"alice": "alice@example.edu"}, str(tmp_path),
                                mode=settings.EXECUTE)
    assert records[0].status == vocabulary.DONE


def test_a_test_send_that_failed_is_still_a_failure(tmp_path, monkeypatch):
    _oauth(monkeypatch)
    monkeypatch.setenv(email_user.TEST_EMAIL_ENV, "me@example.edu")
    _graph(monkeypatch, on_send=_refused(403, '{"error": {"message": "no"}}'))
    grouped = user_group.group(kill_jobs.decide([_observation()], spare=[]), batch="B1")

    records = email_user.notify(grouped, {"alice": "alice@example.edu"}, str(tmp_path),
                                mode=settings.TEST)
    assert records[0].status == vocabulary.FAILED


def test_the_audience_check_answers_all_four_combinations(tmp_path, monkeypatch):
    from sgpu.sweep import settings
    cases = {
        (email_user.TEST, True): "me@example.edu",
        (email_user.TEST, False): None,
        (email_user.EXECUTE, True): None,
        (email_user.EXECUTE, False): "",
        (settings.DRY, True): "",
        (settings.DRY, False): "",
    }
    for (mode, has_redirect), want in cases.items():
        monkeypatch.setenv(email_user.TEST_EMAIL_ENV,
                           "me@example.edu" if has_redirect else "")
        monkeypatch.setattr(email_user, "mail_settings",
                            lambda: email_user.MailSettings(
                                test_email="me@example.edu" if has_redirect else ""))
        if want is None:
            with pytest.raises(settings.ConfigError):
                email_user.check_audience(mode)
        else:
            assert email_user.check_audience(mode) == want, (mode, has_redirect)


def test_the_retired_redirect_variable_is_refused_rather_than_ignored(tmp_path, monkeypatch):
    from sgpu.sweep import settings
    monkeypatch.setattr(email_user, "mail_settings", lambda: email_user.MailSettings())
    monkeypatch.setenv(email_user.TEST_EMAIL_ENV, "")
    monkeypatch.setenv(email_user.RETIRED_REDIRECT_ENV, "me@example.edu")

    for mode in (settings.DRY, email_user.TEST, email_user.EXECUTE):
        with pytest.raises(settings.ConfigError) as refused:
            email_user.check_audience(mode)
        said = str(refused.value)
        assert email_user.RETIRED_REDIRECT_ENV in said, "it has to name what is in the way"
        assert email_user.TEST_EMAIL_ENV in said, "and what to export instead"


def test_a_notice_on_disk_is_not_readable_by_everybody(tmp_path, monkeypatch):
    monkeypatch.setenv("SGPU_SWEEP_MAIL_DOMAIN", "example.edu")
    artifact = _artifact(tmp_path, [_observation(jobid="1")])
    actions, notices = tmp_path / "actions", tmp_path / "notices"
    assert kill_jobs.main([artifact, "--out", str(actions)]) == 0
    kills = sorted(actions.glob("kills_*.jsonl"))[0]
    assert user_group.main([str(kills), "--out", str(actions),
                            "--batch", "2026-08-12T20:00:00Z"]) == 0
    grouping = sorted(actions.glob("usergroup_*.json"))[0]
    assert email_user.main([str(grouping), "--out", str(actions),
                            "--notices", str(notices)]) == 0

    written = sorted(notices.glob("*.eml"))
    assert written, "the message is filed whether or not it is sent"
    for path in written:
        assert stat.S_IMODE(os.stat(str(path)).st_mode) == records.FILE_MODE


def test_a_test_and_an_execute_cannot_both_be_asked_for(tmp_path):
    from sgpu.sweep import cli
    assert cli.invoke(["email-users", "--test", "--execute"], command="sweep") == 2


def test_a_job_outside_only_is_skipped_visibly(tmp_path, monkeypatch):
    _config_gate(tmp_path, monkeypatch, '[kill.only]\npartitions = ["other"]\n')
    decided = kill_jobs.decide([_observation()])
    assert decided[0].status == vocabulary.SKIPPED
    assert decided[0].detail == "no [kill.only] entry matches: partition gpu"


def test_a_job_outside_only_never_reaches_scancel(tmp_path, monkeypatch):
    _config_gate(tmp_path, monkeypatch, '[kill.only]\npartitions = ["other"]\n')
    slurm = _Scheduler(_now())
    kill_jobs.decide([_observation()], execute=True, scheduler=slurm, recheck=_still_idle)
    assert slurm.cancelled == [] and slurm.asked == []


def test_the_mail_gate_skips_a_user_visibly(tmp_path, monkeypatch):
    _config_gate(tmp_path, monkeypatch, '[mail.never]\nusers = ["alice"]\n')
    grouped = user_group.group(kill_jobs.decide([_observation()], spare=[]), batch="B1")
    records = email_user.notify(grouped, {"alice": "alice@example.edu"}, str(tmp_path))
    assert [r.status for r in records] == [vocabulary.SKIPPED]
    assert records[0].detail == "user alice is on the [mail.never] list"
    assert records[0].target == ""
    assert list(pathlib.Path(str(tmp_path)).glob("*.eml")) == [], "no message was composed"


def test_the_skip_reason_is_not_counted_as_a_missing_address(tmp_path, monkeypatch):
    _config_gate(tmp_path, monkeypatch, '[mail.never]\nusers = ["alice"]\n')
    grouped = user_group.group(kill_jobs.decide([_observation()], spare=[]), batch="B1")
    records = email_user.notify(grouped, {"alice": "alice@example.edu"}, str(tmp_path))
    assert not records[0].detail.startswith("no address for")


def test_a_partition_exclusion_keeps_the_users_other_jobs(tmp_path, monkeypatch):
    _config_gate(tmp_path, monkeypatch, '[mail.never]\npartitions = ["gpu"]\n')
    decided = kill_jobs.decide([_observation(jobid="1", partition="gpu"),
                                _observation(jobid="2", partition="other")], spare=[])
    grouped = user_group.group(decided, batch="B1")
    records = email_user.notify(grouped, {"alice": "alice@example.edu"}, str(tmp_path))
    by_job = {r.jobid: r for r in records}
    assert by_job["1"].status == vocabulary.SKIPPED and "[mail.never]" in by_job["1"].detail
    assert by_job["2"].status == vocabulary.PLANNED, "the other partition still gets a notice"
    filed = next(pathlib.Path(str(tmp_path)).glob("*.eml")).read_text()
    assert "other" in filed and "1 idle" in filed, "and the count matches what is in it"


def test_the_copy_address_is_bcc_over_graph(monkeypatch, tmp_path):
    _oauth(monkeypatch)
    monkeypatch.setenv(email_user.COPY_ENV, "archive@example.edu")
    posted = _graph(monkeypatch, posted=[])
    grouped = user_group.group(kill_jobs.decide([_observation()], spare=[]), batch="B1")

    email_user.notify(grouped, {"alice": "alice@example.edu"}, str(tmp_path),
                      mode=settings.EXECUTE)

    body = json.loads(posted[-1].data)["message"]
    assert [r["emailAddress"]["address"] for r in body["toRecipients"]] == ["alice@example.edu"]
    assert [r["emailAddress"]["address"] for r in body["bccRecipients"]] == \
        ["archive@example.edu"]


def test_no_copy_address_sends_no_bcc_field(monkeypatch, tmp_path):
    _oauth(monkeypatch)
    monkeypatch.delenv(email_user.COPY_ENV, raising=False)
    posted = _graph(monkeypatch, posted=[])
    grouped = user_group.group(kill_jobs.decide([_observation()], spare=[]), batch="B1")

    email_user.notify(grouped, {"alice": "alice@example.edu"}, str(tmp_path),
                      mode=settings.EXECUTE)
    assert "bccRecipients" not in json.loads(posted[-1].data)["message"]


def test_a_test_round_sends_no_copy(monkeypatch, tmp_path):
    _oauth(monkeypatch)
    monkeypatch.setenv(email_user.TEST_EMAIL_ENV, "me@example.edu")
    monkeypatch.setenv(email_user.COPY_ENV, "archive@example.edu")
    posted = _graph(monkeypatch, posted=[])
    grouped = user_group.group(kill_jobs.decide([_observation()], spare=[]), batch="B1")

    email_user.notify(grouped, {"alice": "alice@example.edu"}, str(tmp_path),
                      mode=settings.TEST)

    body = json.loads(posted[-1].data)["message"]
    assert [r["emailAddress"]["address"] for r in body["toRecipients"]] == ["me@example.edu"]
    assert "bccRecipients" not in body, "a test must not copy the archive"


def test_the_copy_is_invisible_to_the_user_but_kept_on_disk(monkeypatch, tmp_path):
    _oauth(monkeypatch)
    monkeypatch.setenv(email_user.COPY_ENV, "archive@example.edu")
    _graph(monkeypatch)
    grouped = user_group.group(kill_jobs.decide([_observation()], spare=[]), batch="B1")

    email_user.notify(grouped, {"alice": "alice@example.edu"}, str(tmp_path),
                      mode=settings.EXECUTE)

    filed = next(pathlib.Path(str(tmp_path)).glob("*.eml")).read_text()
    assert "Bcc: archive@example.edu" in filed
    assert "Cc:" not in filed


def test_the_redirect_still_redirects_over_graph(monkeypatch, tmp_path):
    _oauth(monkeypatch)
    monkeypatch.setenv(email_user.TEST_EMAIL_ENV, "me@example.edu")
    posted = _graph(monkeypatch, posted=[])
    grouped = user_group.group(kill_jobs.decide([_observation()], spare=[]), batch="B1")
    records = email_user.notify(grouped, {"alice": "alice@example.edu"}, str(tmp_path),
                                mode=settings.EXECUTE)
    body = json.loads(posted[-1].data)["message"]
    headers = {h["name"]: h["value"] for h in body["internetMessageHeaders"]}
    assert [r["emailAddress"]["address"] for r in body["toRecipients"]] == ["me@example.edu"]
    assert headers["X-Waste-Sweep-Would-Go-To"] == "alice@example.edu"
    assert records[0].target == "alice@example.edu"


def test_the_probe_reports_a_granted_permission_without_sending(monkeypatch):
    _oauth(monkeypatch)
    posted = _graph(monkeypatch, posted=[], roles=["Mail.Send"])
    ok, lines = oauth_mail.probe("", "cluster@example.edu")
    report = "\n".join(lines)
    assert ok
    assert "Mail.Send is granted" in report
    assert [r.full_url.rsplit("/", 1)[-1] for r in posted] == ["token"]


def test_the_probe_names_an_unconsented_permission_as_the_admin_step_it_is(monkeypatch):
    _oauth(monkeypatch)
    _graph(monkeypatch, roles=["Mail.Read"])
    ok, lines = oauth_mail.probe("", "cluster@example.edu")
    report = "\n".join(lines)
    assert not ok
    assert "Mail.Send is not granted" in report and "Mail.Read" in report
    assert "Global Admin" in report


def test_the_probe_says_what_it_could_not_check(monkeypatch):
    _oauth(monkeypatch)
    _graph(monkeypatch, roles=["Mail.Send"])
    report = "\n".join(oauth_mail.probe("", "cluster@example.edu")[1])
    assert "ApplicationAccessPolicy" in report and "403" in report


def test_the_probe_never_prints_the_secret(monkeypatch):
    _oauth(monkeypatch, secret="AbC~verySecret123")
    _graph(monkeypatch, roles=["Mail.Send"])
    report = "\n".join(oauth_mail.probe("", "cluster@example.edu")[1])
    assert "AbC~verySecret123" not in report
    assert "set (17 characters, not shown)" in report


def test_a_refused_token_is_reported_as_the_secret_and_not_a_permission(monkeypatch):
    _oauth(monkeypatch)
    _graph(monkeypatch, on_token=_refused(401, json.dumps({
        "error_description": "AADSTS7000215: Invalid client secret provided."})))
    ok, lines = oauth_mail.probe("", "cluster@example.edu")
    report = "\n".join(lines)
    assert not ok
    assert "AADSTS7000215" in report
    assert "not a permission" in report


@pytest.mark.parametrize("answer", [
    _Reply(200, "[1]"), _Reply(200, "not json"), _Reply(204),
    _Reply(200, json.dumps({"access_token": "eyJx.y", "token_type": "mac"})), _Endless(200),
], ids=["list", "not-json", "no-content", "type-mac", "endless"])
def test_the_probe_reports_a_malformed_token_answer_as_that_and_not_as_a_refusal(monkeypatch,
                                                                                 answer):
    _oauth(monkeypatch)
    _graph(monkeypatch, on_token=answer)
    ok, lines = oauth_mail.probe("", "cluster@example.edu")
    report = "\n".join(lines)
    assert not ok
    assert "token      : unusable answer; " in report
    assert "refused" not in report and "A refusal here" not in report
    assert "AADSTS7000222" not in report


def test_a_token_that_does_not_decode_is_could_not_tell_rather_than_not_granted(monkeypatch):
    _oauth(monkeypatch)
    _graph(monkeypatch)
    ok, lines = oauth_mail.probe("", "cluster@example.edu")
    assert ok
    assert "could not read the token's roles" in "\n".join(lines)


def test_granted_roles_survives_anything_that_is_not_a_token():
    def carrying(claims):
        return "eyJ.%s.x" % base64.urlsafe_b64encode(claims.encode()).decode().rstrip("=")

    for rubbish in ("", "a.b.c", "not a token at all", "eyJ.%%%.x", carrying("[1]"),
                    carrying("5"), carrying('"Mail.Send"'), carrying('{"roles": "Mail.Send"}'),
                    carrying('{"roles": [["Mail.Send"]]}'), carrying("[" * 5000)):
        assert oauth_mail.granted_roles(rubbish) is None, rubbish[:40]


def test_check_transport_answers_for_sendmail_too(monkeypatch, capsys):
    monkeypatch.setenv("SGPU_SWEEP_MAIL_TRANSPORT", "sendmail")
    monkeypatch.setenv("SGPU_SWEEP_SENDMAIL", "/definitely/not/here")
    assert email_user.report_transport() == 1
    printed = capsys.readouterr().out
    assert "not found" in printed
    assert "Not checked" in printed


def test_check_transport_needs_no_grouping_and_composes_nothing(tmp_path, monkeypatch, capsys):
    program = tmp_path / "sendmail"
    program.write_text('#!/bin/sh\ntouch "$0.ran"\nexit 1\n')
    program.chmod(0o755)
    monkeypatch.setenv("SGPU_SWEEP_MAIL_TRANSPORT", "sendmail")
    monkeypatch.setenv("SGPU_SWEEP_SENDMAIL", str(program))

    def forbidden(*_args, **_kwargs):
        raise AssertionError("the transport check composed or sent a notice")

    for name in ("compose", "notify", "send", "send_recorded", "_send_sendmail", "_send_oauth"):
        monkeypatch.setattr(email_user, name, forbidden)
    assert email_user.main(["--check-transport"]) == 0
    out = capsys.readouterr().out
    assert "transport  : sendmail\n" in out
    assert "binary     : %s\n" % program in out
    assert not (tmp_path / "sendmail.ran").exists()


def test_composing_without_its_arguments_says_which_one_is_missing(capsys):
    assert email_user.main([]) == 2
    said = capsys.readouterr().err
    assert "FILE" in said and "--out" in said and "--check-transport" in said


def _credentials_file(tmp_path, mode=0o600, **values):
    path = tmp_path / "o365-secret.toml"
    path.write_text("".join('%s = "%s"\n' % kv for kv in values.items()))
    path.chmod(mode)
    return str(path)


def test_a_world_readable_credentials_file_is_refused(tmp_path):
    path = _credentials_file(tmp_path, mode=0o644, tenant_id="t", client_id="c",
                             client_secret="s")
    with pytest.raises(Exception) as raised:
        oauth_mail.credentials(path)
    assert "world-readable" in str(raised.value) and "chmod 600" in str(raised.value)


def test_a_group_readable_credentials_file_warns_and_is_used(tmp_path, capsys):
    path = _credentials_file(tmp_path, mode=0o640, tenant_id="t", client_id="c",
                             client_secret="s")
    assert oauth_mail.credentials(path).tenant_id == "t"
    assert "group-readable" in capsys.readouterr().err


def test_the_credentials_come_from_the_file_and_the_environment_wins(tmp_path, monkeypatch):
    path = _credentials_file(tmp_path, tenant_id="t-file", client_id="c-file",
                             client_secret="s-file")
    assert oauth_mail.credentials(path).client_id == "c-file"
    monkeypatch.setenv(oauth_mail.CLIENT_ENV, "c-env")
    creds = oauth_mail.credentials(path)
    assert (creds.client_id, creds.tenant_id) == ("c-env", "t-file")


def test_a_missing_credential_names_every_way_of_supplying_it(tmp_path):
    path = _credentials_file(tmp_path, tenant_id="t")
    with pytest.raises(Exception) as raised:
        oauth_mail.credentials(path)
    said = str(raised.value)
    assert "client_id" in said and "client_secret" in said and "tenant_id" not in said
    assert "SGPU_SWEEP_O365_CLIENT_SECRET" in said and path in said


def test_oauth_refuses_the_default_from_address(monkeypatch):
    oauth_mail.forget_tokens()
    monkeypatch.setenv("SGPU_SWEEP_MAIL_TRANSPORT", "oauth")
    monkeypatch.delenv("SGPU_SWEEP_MAIL_FROM", raising=False)
    monkeypatch.setenv(oauth_mail.TENANT_ENV, "t")
    monkeypatch.setenv(oauth_mail.CLIENT_ENV, "c")
    monkeypatch.setenv(oauth_mail.SECRET_ENV, "s")
    problem = email_user.transport_problem()
    assert "from_address" in problem and "sgpu-sweep@localhost" in problem


def test_a_configured_transport_reports_no_problem(monkeypatch):
    _oauth(monkeypatch)
    assert email_user.transport_problem() == ""
    monkeypatch.setenv("SGPU_SWEEP_MAIL_TRANSPORT", "sendmail")
    assert email_user.transport_problem() == ""


def _cache(tmp_path, name="token.json", mode=0o600, **overrides):
    record = {"version": oauth_mail.CACHE_VERSION, "tenant_id": "tenant-1",
              "client_id": "client-1", "scope": oauth_mail.SCOPE,
              "access_token": "eyJcached.body", "expires_at": time.time() + 3000}
    record.update(overrides)
    path = tmp_path / name
    path.write_text(json.dumps(record))
    path.chmod(mode)
    return str(path)


def _grants(posted):
    return [r for r in posted if "oauth2/v2.0/token" in r.full_url]


def test_a_cached_token_serves_the_next_process_without_a_second_grant(tmp_path, monkeypatch):
    _oauth(monkeypatch)
    posted = _graph(monkeypatch, posted=[])
    creds = oauth_mail.credentials("")
    path = str(tmp_path / "token.json")

    first = oauth_mail.token(creds, path)
    oauth_mail.forget_tokens()
    second = oauth_mail.token(creds, path)

    assert first == second
    assert len(_grants(posted)) == 1, "the second process asked Azure again"


def test_the_cached_token_is_private_and_leaves_no_temporary_behind(tmp_path, monkeypatch):
    _oauth(monkeypatch)
    _graph(monkeypatch)
    path = tmp_path / "token.json"
    oauth_mail.token(oauth_mail.credentials(""), str(path))

    assert stat.S_IMODE(os.stat(str(path)).st_mode) == 0o600
    assert [p.name for p in tmp_path.iterdir()] == ["token.json"]


def test_the_cache_holds_no_client_secret(tmp_path, monkeypatch):
    _oauth(monkeypatch, secret="AbC~verySecret123")
    _graph(monkeypatch)
    path = tmp_path / "token.json"
    oauth_mail.token(oauth_mail.credentials(""), str(path))

    raw = path.read_text()
    assert "AbC~verySecret123" not in raw and "client_secret" not in raw
    assert set(json.loads(raw)) == {
        "version", "tenant_id", "client_id", "scope", "access_token", "expires_at",
        "expires_at_utc", "obtained_at", "note"}, "a field was added without a decision"


def test_a_cache_that_cannot_be_written_never_fails_the_round(tmp_path, monkeypatch, capsys):
    _oauth(monkeypatch)
    _graph(monkeypatch)

    def refused(*args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(records.tempfile, "mkstemp", refused)
    monkeypatch.setenv(email_user.CACHE_ENV, str(tmp_path / "token.json"))

    assert email_user.send(_notice(), execute=True) == ("done", "")
    said = capsys.readouterr().err
    assert "was not cached" in said and "unaffected" in said

    assert email_user.send(_notice(), execute=True) == ("done", "")
    assert capsys.readouterr().err == "", "warn-once, or a round of eighty says it eighty times"


def test_a_cache_written_for_another_app_registration_is_never_presented(tmp_path, monkeypatch):
    _oauth(monkeypatch)
    creds = oauth_mail.credentials("")
    for field, value in (("tenant_id", "other-tenant"), ("client_id", "other-client"),
                         ("scope", "https://example.invalid/.default")):
        oauth_mail.forget_tokens()
        posted = _graph(monkeypatch, posted=[])
        path = _cache(tmp_path, name="%s.json" % field, **{field: value})
        assert oauth_mail.token(creds, path) == "eyJheader.body", field
        assert len(_grants(posted)) == 1, field


def test_an_expired_cached_token_is_replaced_rather_than_used(tmp_path, monkeypatch):
    _oauth(monkeypatch)
    posted = _graph(monkeypatch, posted=[])
    path = _cache(tmp_path, expires_at=time.time() - 1)

    assert oauth_mail.token(oauth_mail.credentials(""), path) == "eyJheader.body"
    assert len(_grants(posted)) == 1
    assert json.loads(pathlib.Path(path).read_text())["expires_at"] > time.time()


def test_a_corrupt_cache_is_a_miss_and_says_nothing(tmp_path, monkeypatch, capsys):
    _oauth(monkeypatch)
    creds = oauth_mail.credentials("")
    for content in ("not json at all", '{"version": 1, "access_token"', "", "[]", _DEEP):
        oauth_mail.forget_tokens()
        posted = _graph(monkeypatch, posted=[])
        path = tmp_path / "token.json"
        path.write_text(content)
        path.chmod(0o600)

        assert oauth_mail.token(creds, str(path)) == "eyJheader.body", repr(content)
        assert len(_grants(posted)) == 1, repr(content)
        assert capsys.readouterr().err == "", repr(content)
        assert json.loads(path.read_text())["access_token"] == "eyJheader.body"


@pytest.mark.parametrize("overrides", [
    lambda now: {"expires_at": float("nan")},
    lambda now: {"expires_at": float("inf")},
    lambda now: {"expires_at": 10 ** 400},
    lambda now: {"expires_at": "nan"},
    lambda now: {"expires_at": None},
    lambda now: {"expires_at": now + 30 * 86400},
    lambda now: {"access_token": 5},
    lambda now: {"access_token": "eyJcached.body\r\nX-Sent: yes"},
], ids=["expiry-nan", "expiry-inf", "expiry-huge", "expiry-string", "expiry-null",
        "expiry-far", "token-number", "token-header"])
def test_a_cached_token_that_is_not_valid_is_a_miss_and_says_nothing(tmp_path, monkeypatch,
                                                                     capsys, overrides):
    _oauth(monkeypatch)
    posted = _graph(monkeypatch, posted=[])
    path = _cache(tmp_path, **overrides(time.time()))

    assert oauth_mail.token(oauth_mail.credentials(""), path) == "eyJheader.body"
    assert len(_grants(posted)) == 1
    assert capsys.readouterr().err == ""
    assert json.loads(pathlib.Path(path).read_text())["access_token"] == "eyJheader.body"


def test_a_group_readable_cache_is_refused_rather_than_trusted(tmp_path, monkeypatch, capsys):
    _oauth(monkeypatch)
    posted = _graph(monkeypatch, posted=[])
    path = _cache(tmp_path, mode=0o640)

    assert oauth_mail.token(oauth_mail.credentials(""), path) == "eyJheader.body"
    assert len(_grants(posted)) == 1
    said = capsys.readouterr().err
    assert "0640" in said and path in said and "ignoring" in said


def test_nothing_is_written_when_no_cache_is_configured(tmp_path, monkeypatch):
    _oauth(monkeypatch)
    _graph(monkeypatch)
    monkeypatch.chdir(tmp_path)

    assert oauth_mail.token(oauth_mail.credentials("")) == "eyJheader.body"
    assert list(tmp_path.iterdir()) == []


def test_a_dry_run_writes_no_token_cache(tmp_path, monkeypatch):
    _oauth(monkeypatch)
    cache = tmp_path / "token.json"
    monkeypatch.setenv(email_user.CACHE_ENV, str(cache))
    monkeypatch.setenv("SGPU_SWEEP_MAIL_DOMAIN", "example.edu")

    artifact = _artifact(tmp_path, [_observation(jobid="1")])
    actions, notices = tmp_path / "actions", tmp_path / "notices"
    assert kill_jobs.main([artifact, "--out", str(actions)]) == 0
    decisions = sorted(actions.glob("kills_*.jsonl"))
    assert user_group.main([str(decisions[0]), "--out", str(actions),
                            "--batch", "2026-08-12T20:00:00Z"]) == 0
    grouping = sorted(actions.glob("usergroup_*.json"))
    assert email_user.main([str(grouping[0]), "--out", str(actions),
                            "--notices", str(notices)]) == 0
    assert not cache.exists(), "a dry run asked for a token"


def test_the_probe_names_the_token_cache(tmp_path, monkeypatch):
    _oauth(monkeypatch)
    _graph(monkeypatch, roles=["Mail.Send"])
    path = str(tmp_path / "token.json")

    ok, lines = oauth_mail.probe("", "cluster@example.edu")
    assert ok and any("never written to disk" in line for line in lines)

    oauth_mail.forget_tokens()
    ok, lines = oauth_mail.probe("", "cluster@example.edu", path)
    assert ok and any(line.startswith("cache      : written") for line in lines)

    oauth_mail.forget_tokens()
    ok, lines = oauth_mail.probe("", "cluster@example.edu", path)
    assert ok and any(line.startswith("cache      : reused") for line in lines)


def test_one_user_across_three_partitions_gets_one_entry():
    decisions = []
    for partition in ("kempner_h100", "kempner_h200", "kempner_rtx"):
        decisions += kill_jobs.decide([_observation(jobid="j-" + partition,
                                                    partition=partition)], spare=[])
    grouped = user_group.group(decisions, batch="B1")
    assert len(grouped["users"]) == 1
    entry = grouped["users"][0]
    assert entry["jobs"] == 3
    assert [g["partition"] for g in entry["partitions"]] == [
        "kempner_h100", "kempner_h200", "kempner_rtx"]


def test_spared_jobs_are_not_in_anybody_notice():
    decisions = kill_jobs.decide([_observation(jobid="1", account="kempner_dev"),
                                  _observation(jobid="2")], spare=["kempner_dev"])
    grouped = user_group.group(decisions, batch="B1")
    listed = [j["jobid"] for u in grouped["users"]
              for g in u["partitions"] for j in g["jobs"]]
    assert listed == ["2"]


def test_grouping_is_sorted_so_two_rounds_diff_cleanly():
    decisions = [kill_jobs.decide([_observation(jobid=j, user=u)], spare=[])[0]
                 for j, u in (("2", "bob"), ("1", "bob"), ("3", "alice"))]
    grouped = user_group.group(decisions, batch="B1")
    assert [u["user"] for u in grouped["users"]] == ["alice", "bob"]
    assert [j["jobid"] for j in grouped["users"][1]["partitions"][0]["jobs"]] == ["1", "2"]


def test_the_mapping_beats_the_domain_fallback():
    assert email_user.address_for("alice", {"alice": "alice@lab.example.edu"},
                                  domain="example.edu") == "alice@lab.example.edu"
    assert email_user.address_for("bob", {}, domain="example.edu") \
        == "bob@example.edu"


def test_a_user_with_no_address_is_skipped_and_the_rest_still_go(tmp_path):
    decisions = (kill_jobs.decide([_observation(jobid="1", user="alice")], spare=[])
                 + kill_jobs.decide([_observation(jobid="2", user="nobody")], spare=[]))
    grouped = user_group.group(decisions, batch="B1")
    records = email_user.notify(grouped, {"alice": "alice@example.edu"},
                                str(tmp_path), domain="")
    by_user = {r.user: r for r in records}
    assert by_user["alice"].status == "planned"
    assert by_user["nobody"].status == "skipped"
    assert "no address" in by_user["nobody"].detail


def test_one_message_per_user_however_many_jobs(tmp_path):
    decisions = [kill_jobs.decide([_observation(jobid=str(i))], spare=[])[0]
                 for i in range(4)]
    grouped = user_group.group(decisions, batch="B1")
    records = email_user.notify(grouped, {"alice": "alice@example.edu"}, str(tmp_path))
    assert len(list(tmp_path.glob("*.eml"))) == 1
    assert len(records) == 4
    assert len({r.batch for r in records}) == 1


def test_a_dry_run_notice_says_nothing_was_cancelled(tmp_path):
    grouped = user_group.group(kill_jobs.decide([_observation()], spare=[]), batch="B1")
    email_user.notify(grouped, {"alice": "alice@example.edu"}, str(tmp_path))
    body = list(tmp_path.glob("*.eml"))[0].read_text()
    assert "Nothing has been canceled" in body
    assert "never ran" in body


def test_a_notice_about_real_kills_does_not_claim_nothing_happened(tmp_path, monkeypatch):
    killed = _execute([_observation()], _Scheduler(_now()))
    assert killed[0].status == "done"
    grouped = user_group.group(killed, batch="B1")
    email_user.notify(grouped, {"alice": "alice@example.edu"}, str(tmp_path))
    body = list(tmp_path.glob("*.eml"))[0].read_text()
    assert "Nothing has been canceled" not in body
    assert "has been canceled" in body
    assert "welcome to resubmit" in body


def _decision_file(tmp_path, decisions, name="kills_gpu_R1.jsonl"):
    path = tmp_path / name
    path.write_text("".join(json.dumps(d.to_dict() if hasattr(d, "to_dict") else d) + "\n"
                            for d in decisions))
    return str(path)


def test_kill_decisions_load(empty_store, tmp_path):
    path = _decision_file(tmp_path, kill_jobs.decide([_observation()], spare=[]))
    assert load_actions.load_file(empty_store, path) == 1
    row = empty_store.execute("SELECT jobid, action, status FROM job_actions").fetchone()
    assert row == ("100", "kill", "planned")


def test_kills_and_emails_share_one_code_path(empty_store, tmp_path):
    kills = kill_jobs.decide([_observation()], spare=[])
    grouped = user_group.group(kills, batch="B1")
    emails = email_user.notify(grouped, {"alice": "a@example.edu"}, str(tmp_path))
    load_actions.load_file(empty_store, _decision_file(tmp_path, kills))
    load_actions.load_file(empty_store, _decision_file(tmp_path, emails, "email_B1.jsonl"))
    assert empty_store.execute("SELECT COUNT(*) FROM job_actions").fetchone()[0] == 2
    assert sorted(r[0] for r in empty_store.execute("SELECT action FROM job_actions")) \
        == ["email", "kill"]


def test_loading_the_same_decisions_again_duplicates_nothing(empty_store, tmp_path):
    path = _decision_file(tmp_path, kill_jobs.decide([_observation()], spare=[]))
    load_actions.load_file(empty_store, path)
    load_actions.load_file(empty_store, path)
    assert empty_store.execute("SELECT COUNT(*) FROM job_actions").fetchone()[0] == 1


def test_a_later_outcome_replaces_the_planned_one(empty_store, tmp_path):
    planned = kill_jobs.decide([_observation()], spare=[])
    load_actions.load_file(empty_store, _decision_file(tmp_path, planned))
    done = [dataclasses.replace(planned[0], status="done", detail="canceled")]
    load_actions.load_file(empty_store, _decision_file(tmp_path, done, "kills_gpu_R2.jsonl"))
    assert empty_store.execute("SELECT status, detail FROM job_actions").fetchone() \
        == ("done", "canceled")


def test_a_record_with_no_status_is_rejected_rather_than_stored(empty_store, tmp_path):
    bad = kill_jobs.decide([_observation()], spare=[])[0].to_dict()
    del bad["status"]
    with pytest.raises(KeyError):
        load_actions.load_file(empty_store, _decision_file(tmp_path, [bad]))
    assert empty_store.execute("SELECT COUNT(*) FROM job_actions").fetchone()[0] == 0


def test_a_loaded_file_is_renamed_so_ls_shows_what_reached_the_database(tmp_path):
    path = _decision_file(tmp_path, kill_jobs.decide([_observation()], spare=[]))
    assert load_actions.main([path, "--db", str(tmp_path / "idle.sqlite3")]) == 0
    assert not pathlib.Path(path).exists()
    assert pathlib.Path(path + load_sqlite.LOADED_SUFFIX).exists()


def test_load_actions_while_a_round_holds_the_lock_loads_and_renames_nothing(tmp_path, capsys):
    path = _decision_file(tmp_path, kill_jobs.decide([_observation()], spare=[]))
    store = tmp_path / "idle.sqlite3"
    with settings.round_lock(settings.layout().base):
        assert load_actions.main([path, "--db", str(store)]) == 2
    assert "another round holds" in capsys.readouterr().err
    assert pathlib.Path(path).exists() and not store.exists()
    assert not pathlib.Path(path + load_sqlite.LOADED_SUFFIX).exists()

    assert load_actions.main([path, "--db", str(store)]) == 0
    assert pathlib.Path(path + load_sqlite.LOADED_SUFFIX).exists()


def test_nothing_to_load_is_not_a_failure(tmp_path, capsys):
    assert load_actions.main([str(tmp_path / "kills_*.jsonl"),
                              "--db", str(tmp_path / "idle.sqlite3")]) == 0
    assert "nothing was decided" in capsys.readouterr().err


def test_the_schema_and_the_python_agree_on_the_status_vocabulary():
    schema = load_store.schema_sql()
    match = re.search(r"status\s+TEXT NOT NULL CHECK \(status IN \(([^)]*)\)\)", schema)
    assert match, "the status CHECK constraint moved; this test has to follow it"
    in_sql = {piece.strip().strip("'") for piece in match.group(1).split(",")}
    assert in_sql == set(vocabulary.STATUSES)


def test_the_schema_and_the_python_agree_on_the_action_vocabulary():
    schema = load_store.schema_sql()
    match = re.search(r"action\s+TEXT NOT NULL CHECK \(action IN \(([^)]*)\)\)", schema)
    assert match
    in_sql = {piece.strip().strip("'") for piece in match.group(1).split(",")}
    assert in_sql == set(vocabulary.ACTIONS)


def test_the_stored_columns_are_derived_from_the_record_not_listed_twice():
    assert decision.ACTION_COLUMNS == tuple(
        f.name for f in dataclasses.fields(decision.Decision) if f.metadata["stored"])
    assert "detail" in decision.ACTION_COLUMNS
    for carried in ("account", "name", "summary", "schema"):
        assert carried not in decision.ACTION_COLUMNS


def test_every_stored_column_exists_in_the_table(empty_store):
    in_table = {row[1] for row in empty_store.execute("PRAGMA table_info(job_actions)")}
    assert set(decision.ACTION_COLUMNS) <= in_table


def test_a_record_survives_the_round_trip_through_a_file():
    original = kill_jobs.decide([_observation()], spare=[])[0]
    assert decision.Decision.from_dict(original.to_dict()) == original


def test_a_field_from_a_newer_version_does_not_stop_an_older_reader():
    record = kill_jobs.decide([_observation()], spare=[])[0].to_dict()
    record["something_added_later"] = "x"
    assert decision.Decision.from_dict(record).jobid == "100"


def test_only_a_kill_that_happened_is_notifiable():
    made = kill_jobs.decide([_observation()], spare=[])[0]
    assert made.notifiable
    assert not dataclasses.replace(made, status="skipped").notifiable
    assert not dataclasses.replace(made, action="email").notifiable


def test_an_excluded_user_with_an_address_is_not_reported_as_missing_one(
        tmp_path, monkeypatch):
    _config_gate(tmp_path, monkeypatch, '[mail.only]\npartitions = ["allowed"]\n')
    decided = kill_jobs.decide([_observation(jobid="1", partition="blocked")], spare=[])
    grouped = user_group.group(decided, batch="B1")
    records = email_user.notify(grouped, {"alice": "alice@example.edu"}, str(tmp_path))

    assert records[0].status == vocabulary.SKIPPED
    assert "[mail.only]" in records[0].detail
    assert not records[0].detail.startswith(email_user.NO_ADDRESS)


def test_recipients_check_builds_its_filter_from_the_same_constant():
    assert "'%s%%'" % email_user.NO_ADDRESS in recipients_cmd.SKIPPED


def _gpu_observation(jobid="200", **kw):
    record = _observation(jobid=jobid, qualified=False, **kw)
    record.update(label="inefficient", verdict="inefficient",
                  gpu_label="wasteful", gpu_verdict="wasteful", gpu_qualified=True)
    return record


def test_the_default_label_set_selects_exactly_what_it_always_did():
    both = [_observation(), _gpu_observation()]
    picked = [d.jobid for d in kill_jobs.decide(both, spare=[])]
    assert picked == ["100"], "a gpu-only offender is not in the default kill set"


def test_naming_gpu_wasteful_selects_the_gpu_only_offender():
    both = [_observation(), _gpu_observation()]
    picked = [d.jobid for d in kill_jobs.decide(both, spare=[],
                                                labels=["gpu-wasteful"])]
    assert picked == ["200"]


def test_naming_both_labels_is_the_union():
    both = [_observation(), _gpu_observation()]
    picked = sorted(d.jobid for d in kill_jobs.decide(both, spare=[],
                                                      labels=["wasteful", "gpu-wasteful"]))
    assert picked == ["100", "200"]


def test_an_unknown_label_is_refused_and_names_the_ones_that_work(monkeypatch):
    monkeypatch.setenv(kill_jobs.LABELS_ENV, "wasteful,idle-ish")
    with pytest.raises(settings.ConfigError) as caught:
        kill_jobs.kill_labels()
    assert "idle-ish" in str(caught.value)
    assert "gpu-wasteful" in str(caught.value)


def test_the_label_set_is_a_config_tier_with_the_usual_precedence(monkeypatch, tmp_path):
    monkeypatch.delenv(kill_jobs.LABELS_ENV, raising=False)
    assert kill_jobs.kill_labels() == ["wasteful"], "unset means today's behavior"

    monkeypatch.setenv(kill_jobs.LABELS_ENV, "gpu-wasteful")
    assert kill_jobs.kill_labels() == ["gpu-wasteful"], "environment beats the default"
    assert kill_jobs.kill_labels(flag=["wasteful"]) == ["wasteful"], \
        "a flag beats the environment"


def test_the_health_gate_refuses_a_round_wider_than_the_snapshot_it_judged():
    judged_narrow = judged_health(judged_labels=["wasteful"])
    assert kill_jobs.health_block(judged_narrow, stale_ok=True,
                                  labels=["wasteful"]) is None
    blocked = kill_jobs.health_block(judged_narrow, stale_ok=True,
                                     labels=["wasteful", "gpu-wasteful"])
    assert blocked and "gpu-wasteful" in blocked


def test_a_snapshot_that_does_not_say_which_labels_it_was_judged_for_is_refused():
    unlabeled = judged_health()
    del unlabeled["judged_labels"]
    assert kill_jobs.health_block(unlabeled, stale_ok=True) == kill_jobs.CHECKED_AGAIN % (
        "the snapshot has no judged_labels, which the gate's checks read, so it cannot be "
        "judged again")


def _grouping_file(tmp_path, batch):
    grouped = user_group.group(kill_jobs.decide([_observation()], spare=[]), batch=batch)
    return user_group.write_group(grouped, str(tmp_path))


def test_a_decision_file_that_cannot_be_looked_up_stops_the_grouping(tmp_path, capsys,
                                                                     stat_fails):
    files = []
    for name, jobid in (("kills_a.jsonl", "1"), ("kills_b.jsonl", "2")):
        path = tmp_path / name
        decided = kill_jobs.decide([_observation(jobid=jobid)], spare=[])
        path.write_text("".join(json.dumps(one.to_dict()) + "\n" for one in decided))
        files.append(str(path))
    stat_fails(files[1])
    out = tmp_path / "groups"
    args = user_group.GroupUsersArgs(decisions=tuple(files), out=str(out), batch="B1")
    assert user_group.run_from(args) == 1
    err = capsys.readouterr().err
    assert "%s could not be looked up" % files[1] in err and "Input/output error" in err
    assert not out.exists()


def _email_args(tmp_path, grouping, **mode):
    return email_user.EmailUsersArgs(grouping=grouping, out=str(tmp_path / "actions"),
                                     notices=str(tmp_path / "notices"),
                                     recipients=_recipients(tmp_path, alice="a@example.edu"),
                                     **mode)


def test_an_armed_batch_is_never_sent_twice(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SGPU_SWEEP_BASE", str(tmp_path / "base"))
    sent = []
    monkeypatch.setattr(email_user, "send", lambda message, execute=False:
                        sent.append(message["To"]) or ("done", ""))
    grouping = _grouping_file(tmp_path, "2026-08-12T20:00:00Z")
    assert email_user.run_from(_email_args(tmp_path, grouping, execute=True)) == 0
    assert email_user.run_from(_email_args(tmp_path, grouping, execute=True)) == 1
    assert sent == ["a@example.edu"]
    assert "was already sent" in capsys.readouterr().err


def test_a_dry_run_of_a_batch_does_not_stop_it_being_sent(tmp_path, monkeypatch):
    monkeypatch.setenv("SGPU_SWEEP_BASE", str(tmp_path / "base"))
    sent = []
    monkeypatch.setattr(email_user, "send", lambda message, execute=False:
                        sent.append(execute) or (("done", "") if execute else ("planned", "")))
    grouping = _grouping_file(tmp_path, "2026-08-12T21:00:00Z")
    assert email_user.run_from(_email_args(tmp_path, grouping)) == 0
    assert email_user.run_from(_email_args(tmp_path, grouping, execute=True)) == 0
    assert sent == [False, True]


def test_an_armed_send_waits_for_a_round_that_holds_the_lock(tmp_path, monkeypatch):
    monkeypatch.setenv("SGPU_SWEEP_BASE", str(tmp_path / "base"))
    monkeypatch.setattr(email_user, "send", lambda *a, **k: ("done", ""))
    grouping = _grouping_file(tmp_path, "2026-08-12T22:00:00Z")
    with settings.round_lock(str(tmp_path / "base")):
        with pytest.raises(settings.Busy):
            email_user.run_from(_email_args(tmp_path, grouping, execute=True))


def _send_below_a_new_base(tmp_path, monkeypatch, batch):
    base = tmp_path / "site" / "base"
    monkeypatch.setenv("SGPU_SWEEP_BASE", str(base))
    args = _email_args(tmp_path, _grouping_file(tmp_path, batch), execute=True)
    return dataclasses.replace(args, out=str(base / "actions"), notices=str(base / "notices"))


def test_a_standalone_send_whose_new_base_cannot_reach_the_disk_sends_nothing(tmp_path,
                                                                              monkeypatch):
    args = _send_below_a_new_base(tmp_path, monkeypatch, "2026-08-13T01:00:00Z")
    sent = []
    monkeypatch.setattr(email_user, "send", lambda message, execute=False:
                        sent.append(message["To"]) or ("done", ""))
    site = tmp_path / "site"
    real = os.fsync

    def fsync(fd):
        if site.is_dir() and os.path.samestat(os.fstat(fd), os.stat(site)):
            raise OSError(errno.EIO, "Input/output error")
        real(fd)

    monkeypatch.setattr(os, "fsync", fsync)
    with pytest.raises(settings.ConfigError, match="could not be made and forced to disk"):
        email_user.run_from(args)
    assert sent == [] and not site.exists()


def test_a_standalone_send_forces_its_new_base_to_disk_before_any_mail(tmp_path, monkeypatch,
                                                                      fsyncs):
    args = _send_below_a_new_base(tmp_path, monkeypatch, "2026-08-13T02:00:00Z")
    forced_by_then = []
    monkeypatch.setattr(email_user, "send", lambda message, execute=False:
                        forced_by_then.append(set(fsyncs)) or ("done", ""))
    assert email_user.run_from(args) == 0
    assert len(forced_by_then) == 1
    assert {fsyncs.of(tmp_path), fsyncs.of(tmp_path / "site")} <= forced_by_then[0]


def test_a_batch_another_sender_recorded_while_this_one_waited_is_not_sent_again(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SGPU_SWEEP_BASE", str(tmp_path / "base"))
    sent = []
    monkeypatch.setattr(email_user, "send", lambda message, execute=False:
                        sent.append(message["To"]) or ("done", ""))
    batch = "2026-08-12T23:30:00Z"
    args = _email_args(tmp_path, _grouping_file(tmp_path, batch), execute=True)
    real_lock = settings.round_lock

    @contextlib.contextmanager
    def taken_after_another_sender(directory, active=True, store=""):
        other = records.Journal(email_user.records_path(args.out, batch))
        other.write({"jobid": "100", "action": "email", "status": "done", "user": "alice",
                     "decided_at": batch})
        other.close()
        with real_lock(directory, active=active, store=store) as held:
            yield held

    monkeypatch.setattr(settings, "round_lock", taken_after_another_sender)
    assert email_user.run_from(args) == 1
    assert sent == []
    assert "was already sent" in capsys.readouterr().err


def _record_line(status, outcome=""):
    return json.dumps({"jobid": "100", "action": "email", "status": status, "outcome": outcome,
                       "decided_at": "2026-08-13T00:00:01Z", "user": "alice",
                       "batch": "2026-08-13T00:00:00Z"})


@pytest.mark.parametrize("history,said", [
    (None, "cannot be read in full"),
    (_record_line("planned") + "\n" + _record_line("failed", "sending")[:40],
     "line 2 is not a whole record"),
    (_record_line("failed", "sending") + "\n" + _record_line("done")[:40], "was already sent"),
])
def test_a_batch_whose_records_cannot_be_read_in_full_is_not_sent(tmp_path, monkeypatch, capsys,
                                                                history, said):
    monkeypatch.setenv("SGPU_SWEEP_BASE", str(tmp_path / "base"))
    sent = []
    monkeypatch.setattr(email_user, "send", lambda message, execute=False:
                        sent.append(message["To"]) or ("done", ""))
    batch = "2026-08-13T00:00:00Z"
    args = _email_args(tmp_path, _grouping_file(tmp_path, batch), execute=True)
    journal = pathlib.Path(email_user.records_path(args.out, batch))
    journal.parent.mkdir(parents=True, exist_ok=True)
    if history is None:
        journal.mkdir()
    else:
        journal.write_text(history)
    assert email_user.run_from(args) == 1
    assert sent == []
    err = capsys.readouterr().err
    assert said in err and journal.name in err


def test_a_batch_whose_records_cannot_be_listed_is_not_sent(tmp_path, monkeypatch, capsys,
                                                           scandir_fails):
    monkeypatch.setenv("SGPU_SWEEP_BASE", str(tmp_path / "base"))
    sent = []
    monkeypatch.setattr(email_user, "send", lambda message, execute=False:
                        sent.append(message["To"]) or ("done", ""))
    batch = "2026-08-13T00:00:00Z"
    args = _email_args(tmp_path, _grouping_file(tmp_path, batch), execute=True)
    loaded = pathlib.Path(email_user.records_path(args.out, batch) + ".last")
    loaded.parent.mkdir(parents=True, exist_ok=True)
    loaded.write_text(_record_line("done") + "\n")
    scandir_fails(args.out)
    assert email_user.run_from(args) == 1
    assert sent == []
    err = capsys.readouterr().err
    assert "%s cannot be listed (Permission denied)" % args.out in err
    assert "nothing was sent" in err


def test_a_notice_about_a_canceled_job_is_recorded_as_a_cancellation_notice(tmp_path,
                                                                           monkeypatch):
    monkeypatch.setattr(email_user, "send", lambda message, execute=False: ("done", ""))
    canceled = _execute([_observation(jobid="1")], _Scheduler(_now("1")))
    planned = kill_jobs.decide([_observation(jobid="2")], spare=[])
    out = email_user.notify(user_group.group(canceled + planned, "B1"), {"alice": "a@x"},
                            str(tmp_path), mode=settings.EXECUTE, source=vocabulary.DECIDED)
    assert sorted((one.jobid, one.source) for one in out) == [("1", "killed"),
                                                             ("2", "decided")]


def _stopped_while_the_transport_has_it(message, execute=False):
    raise settings.Terminated("stopped by signal 15")


def _interrupted_notice(empty_store, tmp_path, monkeypatch, decisions, source):
    monkeypatch.setattr(email_user, "send", _stopped_while_the_transport_has_it)
    batch, actions = "2026-10-01T00:00:00Z", str(tmp_path / "actions")
    with pytest.raises(settings.Terminated):
        email_user.send_recorded(user_group.group(decisions, batch), {"alice": "a@x"},
                                 str(tmp_path / "notices"), actions, mode=settings.EXECUTE,
                                 source=source)
    load_actions.load_file(empty_store, email_user.sent_before(actions, batch))


@pytest.mark.parametrize("earlier,asked", [("wasteful", "killed"), ("decided", "decided")])
def test_a_cancellation_notice_stopped_with_the_transport_is_kept_beside_an_earlier_notice(
        empty_store, tmp_path, monkeypatch, earlier, asked):
    from sgpu.sweep import query
    told = decision.for_job(_observation(), decision.EMAIL, "done", "", "2026-09-01T00:00:00Z",
                            target="a@x", source=earlier)
    canceled = _execute([_observation()], _Scheduler(_now()))
    load_actions.load_file(empty_store, _decision_file(tmp_path, [told], "email_told.jsonl"))
    load_actions.load_file(empty_store, _decision_file(tmp_path, canceled, "kills_late.jsonl"))
    _interrupted_notice(empty_store, tmp_path, monkeypatch, canceled, earlier)
    assert sorted(empty_store.execute("SELECT source, status, outcome FROM job_actions"
                                      " WHERE action = 'email'").fetchall()) == \
        sorted([(earlier, "done", ""), ("killed", "failed", "sending")])
    assert query.pending_notices(empty_store, "", source=asked, statuses=("done",))[0] == []


def test_a_dry_run_notice_stopped_with_the_transport_is_kept_beside_a_delivered_warning(
        empty_store, tmp_path, monkeypatch):
    from sgpu.sweep import query
    warned = decision.for_job(_observation(), decision.EMAIL, "done", "", "2026-09-01T00:00:00Z",
                              target="a@x", source=vocabulary.WASTEFUL)
    planned = kill_jobs.decide([_observation()], spare=[])
    load_actions.load_file(empty_store, _decision_file(tmp_path, [warned], "email_told.jsonl"))
    load_actions.load_file(empty_store, _decision_file(tmp_path, planned, "kills_dry.jsonl"))
    _interrupted_notice(empty_store, tmp_path, monkeypatch, planned, vocabulary.DECIDED)
    assert query.pending_notices(empty_store, "", source=vocabulary.DECIDED)[0] == [], \
        "a warning does not stand for the decision notice, which may have gone out"


def test_a_confirmed_cancellation_in_the_store_is_never_overwritten(empty_store, tmp_path):
    done = kill_jobs.decide([_observation()], execute=True, spare=[],
                            scheduler=_Scheduler(_now()), recheck=_still_idle)
    later = kill_jobs.decide([_observation()], spare=[])
    load_actions.load_file(empty_store, _decision_file(tmp_path, done, "kills_a.jsonl"))
    load_actions.load_file(empty_store, _decision_file(tmp_path, later, "kills_b.jsonl"))
    assert empty_store.execute("SELECT status, outcome FROM job_actions").fetchall() == \
        [("done", "confirmed")]


EARLIER, LATER, LATEST = "2026-09-01T00:00:00Z", "2026-09-02T00:00:00Z", "2026-09-03T00:00:00Z"


def _notice_row(status, outcome="", decided_at=LATER, batch=LATER):
    return decision.for_job(_observation(), decision.EMAIL, status, "", decided_at,
                            target="a@x", batch=batch, source=vocabulary.DECIDED,
                            outcome=outcome)


def _cancel_row(status, outcome, decided_at=LATER):
    return decision.for_job(_observation(), decision.KILL, status, "", decided_at,
                            outcome=outcome)


def _of_attempt(one, attempt):
    return dict(one.to_dict(), attempt=attempt)


def _replayed(empty_store, tmp_path, *files):
    for number, rows in enumerate(files):
        load_actions.load_file(empty_store, _decision_file(tmp_path, rows, "replay_%d.jsonl"
                                                           % number))
    return empty_store.execute("SELECT action, status, outcome, decided_at FROM job_actions"
                               " ORDER BY action").fetchall()


def test_replaying_an_older_record_keeps_a_notice_that_may_have_gone_out(empty_store, tmp_path):
    from sgpu.sweep import query
    assert _replayed(empty_store, tmp_path, [_notice_row("failed", "sending")],
                     [_notice_row("planned", decided_at=EARLIER, batch=EARLIER)]) == \
        [("email", "failed", "sending", LATER)]
    job = ("100", "alice", 1_790_000_000)
    assert query.notified(empty_store, [job]) == {job}


@pytest.mark.parametrize("status", ["failed", "skipped"])
def test_replaying_an_older_record_keeps_a_cancellation_that_may_have_happened(
        empty_store, tmp_path, status):
    assert _replayed(empty_store, tmp_path, [_cancel_row(status, vocabulary.ATTEMPTED)],
                     [_cancel_row("planned", vocabulary.SELECTED, EARLIER)],
                     [_cancel_row("skipped", vocabulary.SKIPPED, LATEST)]) == \
        [("kill", status, vocabulary.ATTEMPTED, LATER)]


@pytest.mark.parametrize("answer,kept", [
    (_of_attempt(_notice_row("failed", "", LATER, LATER), "a1"), ("failed", "", LATER)),
    (_of_attempt(_notice_row("failed", "unknown", LATER, LATER), "a1"),
     ("failed", "unknown", LATER)),
    (_notice_row("done", "", LATEST, LATEST), ("done", "", LATEST)),
    (_of_attempt(_notice_row("failed", "", LATEST, LATEST), "a2"), ("failed", "sending", LATER)),
    (_of_attempt(_notice_row("failed", "sending", LATEST, LATEST), "a2"),
     ("failed", "sending", LATER)),
    (_notice_row("skipped", "", LATEST, LATEST), ("failed", "sending", LATER)),
])
def test_only_a_delivery_or_the_same_attempt_settles_a_notice_that_may_have_gone_out(
        empty_store, tmp_path, answer, kept):
    sending = _of_attempt(_notice_row("failed", "sending"), "a1")
    assert _replayed(empty_store, tmp_path, [sending], [answer]) == [("email",) + kept]


@pytest.mark.parametrize("answer,kept", [
    (_of_attempt(_cancel_row("failed", vocabulary.FAILED), "a1"),
     ("failed", vocabulary.FAILED, LATER)),
    (_cancel_row("done", vocabulary.CONFIRMED, LATEST), ("done", vocabulary.CONFIRMED, LATEST)),
    (_cancel_row("skipped", vocabulary.SKIPPED, LATEST), ("failed", vocabulary.ATTEMPTED, LATER)),
])
def test_only_a_cancellation_or_the_same_attempt_settles_an_attempted_one(
        empty_store, tmp_path, answer, kept):
    asked = _of_attempt(_cancel_row("failed", vocabulary.ATTEMPTED), "a1")
    assert _replayed(empty_store, tmp_path, [asked, answer]) == [("kill",) + kept]


@pytest.mark.parametrize("earliest_first", [True, False],
                         ids=["first-confirmation-first", "second-confirmation-first"])
def test_a_second_confirmation_of_a_cancellation_never_makes_its_notice_due_again(
        empty_store, tmp_path, earliest_first):
    from sgpu.sweep import query
    first = _of_attempt(_cancel_row("done", vocabulary.CONFIRMED, EARLIER), "a1")
    second = _cancel_row("done", vocabulary.CONFIRMED, LATEST).to_dict()
    told = decision.for_job(_observation(), decision.EMAIL, "done", "", LATER, target="a@x",
                            source=vocabulary.KILLED)
    loaded, then = (first, second) if earliest_first else (second, first)
    load_actions.load_file(empty_store, _decision_file(tmp_path, [loaded], "kills_a.jsonl"))
    load_actions.load_file(empty_store, _decision_file(tmp_path, [told], "email_a.jsonl"))
    load_actions.load_file(empty_store, _decision_file(tmp_path, [then], "kills_b.jsonl"))
    assert query.pending_notices(empty_store, "", source=vocabulary.KILLED,
                                 statuses=("done",))[0] == []
    assert empty_store.execute("SELECT status, outcome, decided_at, attempt FROM job_actions"
                               " WHERE action = 'kill'").fetchall() == [
        ("done", vocabulary.CONFIRMED, EARLIER, "a1")]


def test_a_confirmation_of_a_run_with_no_start_time_gives_way_to_a_later_one(empty_store,
                                                                            tmp_path):
    first, second = (dict(_cancel_row("done", vocabulary.CONFIRMED, at).to_dict(), start_s=0)
                     for at in (EARLIER, LATEST))
    assert _replayed(empty_store, tmp_path, [first], [second]) == [
        ("kill", "done", vocabulary.CONFIRMED, LATEST)]


def test_an_older_record_never_replaces_a_newer_one(empty_store, tmp_path):
    assert _replayed(empty_store, tmp_path, [_notice_row("planned")],
                     [_notice_row("skipped", decided_at=EARLIER, batch=EARLIER)]) == \
        [("email", "planned", "", LATER)]


def test_a_file_whose_rename_failed_is_loaded_again_without_undoing_later_records(
        empty_store, tmp_path, monkeypatch):
    store = str(tmp_path / "idle.sqlite3")
    older = _decision_file(tmp_path, [_notice_row("planned", decided_at=EARLIER, batch=EARLIER)],
                           "email_a.jsonl")
    newer = _decision_file(tmp_path, [_notice_row("failed", "sending")], "email_b.jsonl")
    real = os.replace

    def stuck(source, target):
        if source == older:
            raise OSError("the directory is read-only")
        return real(source, target)

    monkeypatch.setattr(load_actions.os, "replace", stuck)
    for path in (older, newer, older):
        assert load_actions.run_from(load_actions.LoadActionsArgs(files=(path,), db=store)) == 0
    assert os.path.exists(older)
    assert empty_store.execute("SELECT status, outcome FROM job_actions").fetchall() == \
        [("failed", "sending")]


@pytest.mark.parametrize("uncertain,preview", [
    (_cancel_row("failed", vocabulary.ATTEMPTED), _cancel_row("planned", vocabulary.SELECTED)),
    (_cancel_row("skipped", vocabulary.ATTEMPTED), _cancel_row("skipped", vocabulary.SKIPPED)),
    (_notice_row("failed", "sending"), _notice_row("planned")),
    (_notice_row("failed", "unknown"), _notice_row("skipped")),
])
def test_a_record_of_the_same_second_and_batch_never_settles_an_uncertain_one(
        empty_store, tmp_path, uncertain, preview):
    for order in ((_of_attempt(uncertain, "a1"), preview), (preview, _of_attempt(uncertain, "a1"))):
        empty_store.execute("DELETE FROM job_actions")
        assert _replayed(empty_store, tmp_path, *[[one] for one in order]) == \
            [(uncertain.action, uncertain.status, uncertain.outcome, LATER)]


@pytest.mark.parametrize("asked,answer", [
    (_cancel_row("failed", vocabulary.ATTEMPTED), _cancel_row("failed", vocabulary.FAILED)),
    (_notice_row("failed", "sending"), _notice_row("failed")),
])
def test_an_intent_replayed_after_its_answer_never_undoes_it(empty_store, tmp_path, asked,
                                                             answer):
    answer = _of_attempt(answer, "a1")
    assert _replayed(empty_store, tmp_path, [answer], [_of_attempt(asked, "a1")]) == \
        [(answer["action"], answer["status"], answer["outcome"], LATER)]


def test_only_the_answer_of_the_same_attempt_settles_it_within_one_second(empty_store,
                                                                          tmp_path):
    asked = _of_attempt(_cancel_row("failed", vocabulary.ATTEMPTED), "a1")
    other = _of_attempt(_cancel_row("failed", vocabulary.FAILED), "a2")
    answer = _of_attempt(_cancel_row("failed", vocabulary.FAILED), "a1")
    assert _replayed(empty_store, tmp_path, [asked], [other]) == \
        [("kill", "failed", vocabulary.ATTEMPTED, LATER)]
    assert _replayed(empty_store, tmp_path, [answer]) == \
        [("kill", "failed", vocabulary.FAILED, LATER)]


def test_an_unloaded_record_of_the_same_second_leaves_an_attempt_unresolved(tmp_path):
    actions = tmp_path / "actions"
    actions.mkdir()
    asked = _of_attempt(_cancel_row("failed", vocabulary.ATTEMPTED), "a1")
    (actions / "kills_gpu_a.jsonl").write_text(json.dumps(asked) + "\n")
    (actions / "kills_gpu_b.jsonl").write_text(
        json.dumps(_cancel_row("planned", vocabulary.SELECTED).to_dict()) + "\n")
    assert list(kill_jobs.unresolved("", str(actions))) == [("100", 1_790_000_000)]
    (actions / "kills_gpu_c.jsonl").write_text(
        json.dumps(_of_attempt(_cancel_row("failed", vocabulary.FAILED), "a1")) + "\n")
    assert kill_jobs.unresolved("", str(actions)) == {}


@pytest.mark.parametrize("confirmation", [
    _of_attempt(_cancel_row("done", vocabulary.CONFIRMED, EARLIER), "a1"),
    _cancel_row("done", vocabulary.CONFIRMED, LATER).to_dict(),
], ids=["its-answer", "a-later-round"])
def test_an_older_intent_replayed_after_a_stored_confirmation_repeats_no_confirmation_or_notice(
        empty_store, tmp_path, monkeypatch, confirmation):
    from sgpu.sweep import query
    monkeypatch.setattr(kill_jobs.status_page, "live_block", lambda partition, bounds: None)
    told = decision.for_job(_observation(), decision.EMAIL, "done", "", LATEST, target="a@x",
                            source=vocabulary.KILLED)
    load_actions.load_file(empty_store, _decision_file(tmp_path, [confirmation], "kills_a.jsonl"))
    load_actions.load_file(empty_store, _decision_file(tmp_path, [told], "email_a.jsonl"))
    actions = tmp_path / "actions"
    actions.mkdir()
    _decision_file(actions, [_of_attempt(_cancel_row("failed", vocabulary.ATTEMPTED, EARLIER),
                                         "a1")], "kills_gpu_R1_replayed.jsonl")
    stored = ("SELECT status, outcome, decided_at, attempt FROM job_actions"
              " WHERE action = 'kill'")
    kept = empty_store.execute(stored).fetchall()

    def notices():
        return query.pending_notices(empty_store, "", source=vocabulary.KILLED,
                                     statuses=("done",))[0]

    assert notices() == []
    slurm = _Scheduler(_now(states=("CANCELLED",)))
    _status, written = kill_jobs.decide_records(
        [_observation()], _swept(), str(actions), execute=True, skip_health=True,
        scheduler=slurm, recheck=_still_idle, store=str(tmp_path / "idle.sqlite3"))
    load_actions.load_file(empty_store, written)
    assert notices() == []
    assert empty_store.execute(stored).fetchall() == kept
    assert [(row["status"], row["outcome"]) for row in records.read_jsonl(written)] == [
        ("skipped", "skipped")]
    assert slurm.cancelled == []


def test_an_intent_and_its_answer_share_an_attempt_no_other_record_has(monkeypatch, tmp_path):
    _problems(monkeypatch)
    journal = []
    _execute([_observation(jobid="1"), _observation(jobid="2")],
             _Scheduler(_now(jobid="1"), _now(jobid="2")), journal=journal.append)
    attempts = [one.to_dict().get("attempt", "") for one in journal]
    assert len(attempts) == 4 and all(attempts)
    assert attempts[0] == attempts[1] and attempts[2] == attempts[3]
    assert attempts[0] != attempts[2]
    planned = kill_jobs.decide([_observation()], spare=[])
    assert planned[0].to_dict().get("attempt", "") == ""


def test_a_notice_sent_for_real_shares_one_attempt_across_its_records(monkeypatch, tmp_path):
    monkeypatch.setattr(email_user, "send", lambda message, execute=False: ("done", ""))
    grouped = user_group.group(kill_jobs.decide([_observation(jobid="1"),
                                                 _observation(jobid="2", user="bob")],
                                                spare=[]), "B1")
    journal = []
    email_user.notify(grouped, {"alice": "a@x", "bob": "b@x"}, str(tmp_path),
                      mode=settings.EXECUTE, journal=journal.append)
    by_user = {}
    for one in journal:
        by_user.setdefault(one.user, set()).add(one.to_dict().get("attempt", ""))
    assert len(journal) == 4 and all(len(ids) == 1 and "" not in ids
                                     for ids in by_user.values())
    assert by_user["alice"] != by_user["bob"]
    dry = email_user.notify(grouped, {"alice": "a@x"}, str(tmp_path))
    assert {one.to_dict().get("attempt", "") for one in dry} == {""}


CANCELED_SUBJECT = "[sgpu sweep] 1 idle GPU job of yours was canceled"
SELECTED_SUBJECT = "[sgpu sweep] 1 idle GPU job of yours was selected to be canceled"


@pytest.mark.parametrize("source", [vocabulary.DECIDED, ""], ids=["decided", "unnamed"])
def test_a_decided_group_with_a_canceled_and_a_planned_job_tells_each_what_happened(
        monkeypatch, tmp_path, source):
    _problems(monkeypatch)
    sent = []
    monkeypatch.setattr(email_user, "send",
                        lambda message, execute=False: sent.append(message) or ("done", ""))
    canceled = _execute([_observation(jobid="4101")], _Scheduler(_now(jobid="4101")))
    planned = kill_jobs.decide([_observation(jobid="4202")], spare=[])
    assert [one.status for one in canceled + planned] == ["done", "planned"]
    records_out = email_user.notify(user_group.group(canceled + planned, "B1"), {"alice": "a@x"},
                                    str(tmp_path), mode=settings.EXECUTE, source=source)
    said = {message["Subject"]: email_user.plain_body(message) for message in sent}
    assert sorted(said) == [CANCELED_SUBJECT, SELECTED_SUBJECT]
    canceled_body, selected_body = said[CANCELED_SUBJECT], said[SELECTED_SUBJECT]
    assert "no longer running" in canceled_body and "4101" in canceled_body
    assert "Nothing has been canceled" not in canceled_body and "4202" not in canceled_body
    assert "Nothing has been canceled" in selected_body and "4202" in selected_body
    assert "no longer running" not in selected_body and "4101" not in selected_body
    assert sorted((one.jobid, one.status, one.source) for one in records_out) == [
        ("4101", "done", vocabulary.KILLED), ("4202", "done", source)]
    assert len(list(tmp_path.glob("*.eml"))) == 2, "each notice keeps its filed copy"


def test_a_reused_job_id_keeps_the_record_of_each_job(empty_store, tmp_path):
    first = dict(_observation(jobid="4242", user="alice", run_id="R1"), start_s=1_769_900_000)
    done = kill_jobs.decide([first], execute=True, spare=[], recheck=_still_idle,
                            scheduler=_Scheduler(_now("4242", start=1_769_900_000)))
    second = dict(_observation(jobid="4242", user="bob", run_id="R2"), start_s=1_794_000_000)
    refused = kill_jobs.decide(
        [second], execute=True, spare=[], recheck=_still_idle,
        scheduler=_Scheduler(_now("4242", user="bob", start=1_794_000_000),
                             result=scheduler.Cancelled(vocabulary.FAILED, "permission denied")))
    load_actions.load_file(empty_store, _decision_file(tmp_path, done, "kills_a.jsonl"))
    load_actions.load_file(empty_store, _decision_file(tmp_path, refused, "kills_b.jsonl"))
    assert empty_store.execute("SELECT user, start_s, status FROM job_actions"
                               " ORDER BY start_s").fetchall() == \
        [("alice", 1_769_900_000, "done"), ("bob", 1_794_000_000, "failed")]


def test_a_record_without_a_start_takes_it_from_the_stored_observation(empty_store, tmp_path):
    observed = tmp_path / "idle_R1.jsonl"
    observed.write_text(json.dumps(dict(_observation(), sweep_metrics={})) + "\n")
    load_store.load_file(empty_store, str(observed))
    old = kill_jobs.decide([_observation()], spare=[])[0].to_dict()
    del old["start_s"]
    unobserved = dict(old, jobid="101")
    load_actions.load_file(empty_store, _decision_file(tmp_path, [old, unobserved]))
    assert empty_store.execute("SELECT jobid, start_s FROM job_actions"
                               " ORDER BY jobid").fetchall() == \
        [("100", 1_790_000_000), ("101", 0)]


@pytest.mark.parametrize("stored", [float("inf"), START + 0.5], ids=["infinity", "fraction"])
def test_a_stored_observation_start_that_is_not_whole_leaves_the_start_unknown(
        empty_store, tmp_path, stored):
    observed = tmp_path / "idle_R1.jsonl"
    observed.write_text(json.dumps(dict(_observation(), sweep_metrics={})) + "\n")
    load_store.load_file(empty_store, str(observed))
    empty_store.execute("UPDATE job_observations SET start_s = ?", (stored,))
    empty_store.commit()
    old = kill_jobs.decide([_observation()], spare=[])[0].to_dict()
    del old["start_s"]
    assert load_actions.load_file(empty_store, _decision_file(tmp_path, [old])) == 1
    assert empty_store.execute("SELECT jobid, start_s FROM job_actions").fetchall() == [
        ("100", 0)]


def test_the_outcome_is_stored_with_the_decision(empty_store, tmp_path):
    path = _decision_file(tmp_path, kill_jobs.decide([_observation()], spare=[]))
    load_actions.load_file(empty_store, path)
    assert empty_store.execute("SELECT outcome FROM job_actions").fetchall() == [("selected",)]


def test_an_older_store_gains_the_outcome_column_when_opened_for_writing(tmp_path):
    import sqlite3

    path = tmp_path / "old.sqlite3"
    old = sqlite3.connect(str(path))
    old.executescript("CREATE TABLE job_actions (jobid TEXT NOT NULL, action TEXT NOT NULL,"
                      " status TEXT NOT NULL, decided_at TEXT NOT NULL,"
                      " run_id TEXT NOT NULL DEFAULT '', partition TEXT NOT NULL DEFAULT '',"
                      " user TEXT NOT NULL DEFAULT '', target TEXT NOT NULL DEFAULT '',"
                      " batch TEXT NOT NULL DEFAULT '', detail TEXT NOT NULL DEFAULT '',"
                      " PRIMARY KEY (jobid, action));")
    old.execute("INSERT INTO job_actions (jobid, action, status, decided_at)"
                " VALUES ('1', 'kill', 'done', '2026-08-13T00:00:00Z')")
    old.commit()
    old.close()
    db = load_store.connect(str(path))
    try:
        columns = {row[1]: row[5] for row in db.execute("PRAGMA table_info(job_actions)")}
        rows = db.execute("SELECT jobid, start_s, action, status, outcome, source, attempt"
                          " FROM job_actions").fetchall()
    finally:
        db.close()
    assert {"outcome", "source", "attempt"} <= set(columns)
    assert [name for name, key in sorted(columns.items(), key=lambda c: c[1]) if key] == \
        ["jobid", "start_s", "action", "source"]
    assert rows == [("1", 0, "kill", "done", "", "", "")]


def test_a_check_that_fails_part_way_skips_that_job_and_keeps_the_others(monkeypatch):
    _problems(monkeypatch)
    slurm = _Scheduler(_now(jobid="1"), _now(jobid="2"))

    def flaky(record, labels):
        if record["jobid"] == "2":
            raise ConnectionError("prometheus went away")
        return _fresh()

    decisions = _execute([_observation(jobid="1"), _observation(jobid="2")], slurm,
                         recheck=flaky)
    by_job = {one.jobid: one for one in decisions}
    assert by_job["1"].status == vocabulary.DONE and slurm.cancelled == ["1"]
    assert by_job["2"].status == vocabulary.SKIPPED
    assert "could not finish (ConnectionError" in by_job["2"].detail


def test_the_attempt_is_recorded_before_scancel_and_the_outcome_after(monkeypatch):
    _problems(monkeypatch)
    journal = []
    _execute([_observation(jobid="1")], _Scheduler(_now(jobid="1")), journal=journal.append)
    assert [(one.status, one.outcome) for one in journal] == [
        (vocabulary.FAILED, vocabulary.ATTEMPTED), (vocabulary.DONE, vocabulary.CONFIRMED)]
    assert "may have been sent" in journal[0].detail


def test_a_round_stopped_during_scancel_leaves_the_attempt_on_disk(tmp_path, monkeypatch):
    from sgpu.sweep import records, settings
    _problems(monkeypatch)

    class Stopped(_Scheduler):
        def cancel(self, job):
            raise settings.Terminated("stopped by signal 15")

    journal = records.Journal(str(tmp_path / "kills.jsonl"))
    with pytest.raises(settings.Terminated):
        _execute([_observation(jobid="1")], Stopped(_now(jobid="1")),
                 journal=lambda one: journal.write(one.to_dict()))
    journal.close()
    rows = records.read_jsonl(str(tmp_path / "kills.jsonl"))
    assert [(row["status"], row["outcome"]) for row in rows] == [("failed", "attempted")]


def _decided_while_journaling(tmp_path, slurm, on_intent, **kw):
    """Executes job 1 with a journal that forces each row to a decision file in
    ``tmp_path/actions`` and calls ``on_intent`` once the attempted row is on disk, then loads
    the file into the store ``tmp_path/idle.sqlite3``; returns the decision and the rows."""
    journal = records.Journal(str(tmp_path / "actions" / "kills_gpu_R1.jsonl"))
    intents = []

    def write(one):
        journal.write(one.to_dict())
        if (one.status, one.outcome) == (vocabulary.FAILED, vocabulary.ATTEMPTED) and not intents:
            intents.append(one)
            on_intent()

    try:
        decided, = _execute([_observation(jobid="1")], slurm, journal=write, **kw)
    finally:
        journal.close()
    db = load_store.connect(str(tmp_path / "idle.sqlite3"))
    try:
        load_actions.load_file(db, journal.path)
    finally:
        db.close()
    return decided, records.read_jsonl(journal.path)


def _assert_settled(tmp_path, rows, target):
    """``rows`` are an intent and the skipped row that settles the same attempt, and neither
    the decision file nor the store it was loaded into holds an unresolved scancel."""
    assert [(row["status"], row["outcome"], row["target"]) for row in rows] == [
        ("failed", "attempted", target), ("skipped", "skipped", target)]
    assert rows[0]["attempt"] and rows[0]["attempt"] == rows[1]["attempt"]
    store = str(tmp_path / "idle.sqlite3")
    db = load_store.connect(store)
    try:
        assert db.execute("SELECT status, outcome, attempt FROM job_actions").fetchall() == [
            ("skipped", "skipped", rows[0]["attempt"])]
    finally:
        db.close()
    assert kill_jobs.unresolved("", str(tmp_path / "actions")) == {}
    assert kill_jobs.unresolved(store, str(tmp_path / "no-files")) == {}


@pytest.mark.parametrize("late,canceled", [(0, True), (1, False)])
def test_telemetry_that_goes_stale_while_the_intent_is_written_cancels_nothing(
        tmp_path, monkeypatch, late, canceled):
    _problems(monkeypatch)
    now = int(time.time())
    clock = [now]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    slurm = _Scheduler(_now("1"))

    def slow_disk():
        clock[0] = now + 300 + late

    decided, rows = _decided_while_journaling(
        tmp_path, slurm, slow_disk, recheck=lambda record, labels: Evidence(now, 300))
    assert slurm.cancelled == (["1"] if canceled else [])
    if not canceled:
        assert (decided.status, decided.outcome) == ("skipped", "skipped")
        assert decided.detail == Evidence(now, 300).expired(now + 301)
        _assert_settled(tmp_path, rows, "1")


def _a_minute_bound(tmp_path, monkeypatch):
    """A clock the test moves, and a healthy snapshot of two confirmed jobs swept 59 seconds
    before it reads, under [health] max_evidence_age of 1m; returns both."""
    _config_gate(tmp_path, monkeypatch, '[kill.only]\npartitions = ["gpu"]\n'
                                        '[health]\nmax_evidence_age = "1m"\n')
    monkeypatch.setattr(kill_jobs.status_page, "live_block", lambda partition, bounds: None)
    clock = [int(time.time())]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    return clock, judged_health(swept_at=records.utcnow(clock[0] - 59), wasteful_jobs=2,
                                qualified_jobs=2, either_qualified_jobs=2)


def _aged_round(tmp_path, health, slurm, jobids, recheck=_still_idle):
    _status, path = kill_jobs.decide_records(
        [_observation(jobid=jobid) for jobid in jobids], health, str(tmp_path / "actions"),
        execute=True, scheduler=slurm, recheck=recheck, store=str(tmp_path / "idle.sqlite3"),
        verdict=round_record())
    return [(row["jobid"], row["status"], row["outcome"], row["detail"], row["attempt"])
            for row in records.read_jsonl(path)]


@pytest.mark.parametrize("late,canceled", [(1, True), (2, False)])
def test_a_health_snapshot_that_goes_stale_while_the_intent_is_written_cancels_nothing(
        tmp_path, monkeypatch, late, canceled):
    clock, health = _a_minute_bound(tmp_path, monkeypatch)
    start, write = clock[0], records.Journal.write

    def slow_disk(journal, row):
        write(journal, row)
        if row["outcome"] == vocabulary.ATTEMPTED:
            clock[0] = start + late

    monkeypatch.setattr(records.Journal, "write", slow_disk)
    slurm = _Scheduler(_now("1"))
    rows = _aged_round(tmp_path, health, slurm, ["1"])
    assert slurm.cancelled == (["1"] if canceled else [])
    if not canceled:
        assert [row[:3] for row in rows] == [("1", "failed", "attempted"),
                                             ("1", "skipped", "skipped")]
        assert rows[0][4] and rows[0][4] == rows[1][4]
        assert rows[1][3] == kill_jobs.STALE_NOW % (
            records.utcnow(start - 59), records.utcnow(start + 2),
            "past [health] max_evidence_age of 1m")


def test_a_health_snapshot_that_goes_stale_between_two_jobs_spends_nothing_on_the_second(
        tmp_path, monkeypatch):
    clock, health = _a_minute_bound(tmp_path, monkeypatch)
    start = clock[0]
    measured = []

    class Slow(_Scheduler):
        def cancel(self, job):
            clock[0] = start + 2
            return super().cancel(job)

    def recheck(record, labels):
        measured.append(record["jobid"])
        return _fresh()

    slurm = Slow(_now("1"), _now("2"))
    rows = _aged_round(tmp_path, health, slurm, ["1", "2"], recheck)
    assert slurm.cancelled == ["1"] and measured == ["1"]
    assert [row[:3] for row in rows] == [
        ("1", "failed", "attempted"), ("1", "done", "confirmed"), ("2", "skipped", "skipped")]
    assert rows[2][3:] == (kill_jobs.STALE_NOW % (
        records.utcnow(start - 59), records.utcnow(start + 2),
        "past [health] max_evidence_age of 1m"), "")


def _status_page_round(tmp_path, monkeypatch, required, late, after):
    """One confirmed job under [health.status] component Netscratch, which reads OPERATIONAL
    until its re-measurement takes ``late`` seconds and leaves it ``after``, or unreadable for
    None. Returns the scheduler and the rows decided."""
    _config_gate(tmp_path, monkeypatch, '[kill.only]\npartitions = ["gpu"]\n[health.status]\n'
                                        'url = "https://status.example.org"\nrequired = %s\n'
                                        '[[health.status.components]]\nname = "Netscratch"\n'
                 % ("true" if required else "false"))
    page = {"Netscratch": "OPERATIONAL"}

    def fetch(url, timeout):
        if page["Netscratch"] is None:
            return None
        if url.endswith("/summary.json"):
            return {}
        return {"components": [{"name": "Netscratch", "status": page["Netscratch"]}]}

    monkeypatch.setattr(kill_jobs.status_page, "fetch", fetch)
    monkeypatch.setattr(kill_jobs.status_page, "_CACHE", {})
    clock = [int(time.time()), int(time.monotonic())]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    monkeypatch.setattr(time, "monotonic", lambda: clock[1])

    def slow(record, labels):
        clock[0], clock[1] = clock[0] + late, clock[1] + late
        page["Netscratch"] = after
        return _fresh()

    health = judged_health(status_page={
        "ok": True, "fetched_at": records.utcnow(), "components": {"Netscratch": ["OPERATIONAL"]},
        "maintenance": {}, "missing": [], "unreadable": [], "incidents": []})
    slurm = _Scheduler(_now("1"))
    _status, path = kill_jobs.decide_records(
        [_observation(jobid="1")], health, str(tmp_path / "actions"), execute=True,
        scheduler=slurm, recheck=slow, store=str(tmp_path / "idle.sqlite3"),
        verdict=round_record())
    return slurm, records.read_jsonl(path)


@pytest.mark.parametrize("late,canceled", [(119, True), (120, False)])
def test_a_required_component_that_fails_during_the_re_measurement_stops_the_scancel(
        tmp_path, monkeypatch, late, canceled):
    assert kill_jobs.status_page.CACHE_SECONDS == 120
    slurm, rows = _status_page_round(tmp_path, monkeypatch, True, late, "MAJOROUTAGE")
    assert slurm.cancelled == (["1"] if canceled else [])
    if not canceled:
        assert [(row["status"], row["outcome"]) for row in rows] == [
            ("failed", "attempted"), ("skipped", "skipped")]
        assert rows[0]["attempt"] and rows[0]["attempt"] == rows[1]["attempt"]
        assert rows[1]["detail"] == kill_jobs.STATUS_NOW % "status page: Netscratch is MAJOROUTAGE"
        assert slurm.asked == [["1"]], "Slurm is not asked again once the page refuses"


@pytest.mark.parametrize("required,canceled", [(True, False), (False, True)])
def test_a_status_page_unreadable_at_the_final_check_stops_the_scancel_only_when_required(
        tmp_path, monkeypatch, required, canceled):
    slurm, rows = _status_page_round(tmp_path, monkeypatch, required, 120, None)
    assert slurm.cancelled == (["1"] if canceled else [])
    if not canceled:
        assert [(row["status"], row["outcome"]) for row in rows] == [
            ("failed", "attempted"), ("skipped", "skipped")]
        assert rows[1]["detail"] == kill_jobs.STATUS_NOW % "status page could not be read"


@pytest.mark.parametrize("change,said", [
    (dict(start=START + 600), "requeued or restarted since"),
    (dict(array_task_id=8), "Slurm now gives job id 1 to 4200_8, not to 4200_7"),
], ids=["requeued", "another-element"])
def test_a_job_slurm_changes_while_the_intent_is_written_is_not_canceled(tmp_path, monkeypatch,
                                                                        change, said):
    _problems(monkeypatch)
    element = dict(array_job_id=4200, array_task_id=7)
    slurm = _Scheduler(_now("1", **element))

    def requeued():
        slurm.live["1"] = _now("1", **dict(element, **change))

    decided, rows = _decided_while_journaling(tmp_path, slurm, requeued)
    assert slurm.cancelled == [] and slurm.asked == [["1"], ["1"]]
    assert (decided.status, decided.outcome) == ("skipped", "skipped") and said in decided.detail
    _assert_settled(tmp_path, rows, "4200_7")


def test_a_job_requeued_while_its_nodes_are_read_again_is_not_canceled(tmp_path, monkeypatch):
    slurm = _Scheduler(_now("1"))
    calls = []

    def node_states(partition, timeout, since=None):
        calls.append(partition)
        if len(calls) == 2:
            slurm.live["1"] = _now("1", start=START + 600)
        return disruption.NodeStates({}, NODES, True)

    monkeypatch.setattr(kill_jobs.disruption, "node_states", node_states)
    decided, rows = _decided_while_journaling(tmp_path, slurm, lambda: None)
    assert len(calls) == 2 and slurm.asked == [["1"], ["1"]] and slurm.cancelled == []
    assert (decided.status, decided.outcome) == ("skipped", "skipped")
    assert decided.detail == ("the job started at %d and the observation was of a start at %d, "
                              "so it was requeued or restarted since" % (START + 600, START))
    _assert_settled(tmp_path, rows, "1")


def test_a_final_check_that_fails_settles_the_attempt_as_not_sent(tmp_path, monkeypatch):
    _problems(monkeypatch)
    slurm = _Scheduler(_now("1"))

    def gone(jobids):
        raise ConnectionError("slurmctld went away")

    decided, rows = _decided_while_journaling(
        tmp_path, slurm, lambda: setattr(slurm, "jobs", gone))
    assert slurm.cancelled == []
    assert decided.detail == kill_jobs.UNCHECKED % ("ConnectionError", "slurmctld went away")
    _assert_settled(tmp_path, rows, "1")


def test_a_job_that_passes_every_final_check_after_its_intent_is_canceled(tmp_path, monkeypatch):
    _problems(monkeypatch)
    slurm = _Scheduler(_now("1"))
    decided, rows = _decided_while_journaling(tmp_path, slurm, lambda: None)
    assert slurm.cancelled == ["1"] and slurm.asked == [["1"], ["1"]]
    assert [(row["status"], row["outcome"]) for row in rows] == [
        ("failed", "attempted"), ("done", "confirmed")]
    assert rows[0]["attempt"] == rows[1]["attempt"] and decided.status == "done"


def test_two_rows_of_one_job_run_send_one_scancel_and_keep_its_unknown_outcome(tmp_path,
                                                                               monkeypatch):
    _problems(monkeypatch)
    slurm = _Scheduler(_now("1"), result=scheduler.Cancelled(
        vocabulary.ATTEMPTED, "scancel 1 exited 0, but Slurm did not show the job canceled "
                              "(now RUNNING)"))
    journal = records.Journal(str(tmp_path / "actions" / "kills_gpu_R1.jsonl"))
    try:
        decisions = _execute([_observation(jobid="1"), _observation(jobid="1")], slurm,
                             journal=lambda one: journal.write(one.to_dict()))
    finally:
        journal.close()
    assert slurm.cancelled == ["1"]
    assert [(d.status, d.outcome, d.target) for d in decisions] == [
        ("failed", "attempted", "1"), ("skipped", "attempted", "1")]
    assert decisions[1].detail == kill_jobs.UNRESOLVED % (
        "the scancel of 1 earlier in this round", "")
    assert not decisions[1].attempt
    store = str(tmp_path / "idle.sqlite3")
    db = load_store.connect(store)
    try:
        load_actions.load_file(db, journal.path)
        assert db.execute("SELECT status, outcome, attempt FROM job_actions").fetchall() == [
            ("failed", "attempted", decisions[0].attempt)]
    finally:
        db.close()
    assert list(kill_jobs.unresolved("", str(tmp_path / "actions"))) == [("1", START)]
    assert list(kill_jobs.unresolved(store, str(tmp_path / "no-files"))) == [("1", START)]


@pytest.mark.parametrize("result,again", [
    (scheduler.Cancelled(vocabulary.ATTEMPTED, "not shown canceled"), ("skipped", "attempted")),
    (scheduler.Cancelled(vocabulary.CONFIRMED, "canceled 4200_7"), ("skipped", "skipped")),
    (scheduler.Cancelled(vocabulary.FAILED, "permission denied"), ("skipped", "skipped")),
], ids=["attempted", "confirmed", "failed"])
@pytest.mark.parametrize("first,then", [("4242", "4200_7"), ("4200_7", "4242")],
                         ids=["raw-then-element", "element-then-raw"])
def test_an_array_element_observed_under_both_its_ids_gets_one_scancel(monkeypatch, first, then,
                                                                       result, again):
    _problems(monkeypatch)
    element = _now("4242", array_job_id=4200, array_task_id=7)
    slurm = _Scheduler(element, result=result)
    slurm.live["4200_7"] = element
    decisions = _execute([_observation(jobid=first), _observation(jobid=then)], slurm)
    assert slurm.cancelled == ["4200_7"]
    assert (decisions[1].status, decisions[1].outcome, decisions[1].target) == again + ("4200_7",)
    if again[1] == vocabulary.SKIPPED:
        assert decisions[1].detail == kill_jobs.REPEATED % (
            "4200_7", decisions[0].status, result.outcome, result.detail)


@pytest.mark.parametrize("result,stored", [
    (scheduler.Cancelled(vocabulary.FAILED, "permission denied"), ("failed", "failed")),
    (scheduler.Cancelled(vocabulary.ATTEMPTED, "not shown canceled"), ("failed", "attempted")),
    (scheduler.Cancelled(vocabulary.CONFIRMED, "canceled 4200_7"), ("done", "confirmed")),
], ids=["failed", "attempted", "confirmed"])
@pytest.mark.parametrize("first,then", [("4242", "4242"), ("4242", "4200_7"),
                                        ("4200_7", "4242")],
                         ids=["same-id", "raw-then-element", "element-then-raw"])
def test_a_repeated_row_stays_in_the_decision_file_and_the_store_keeps_the_first(
        tmp_path, monkeypatch, first, then, result, stored):
    _problems(monkeypatch)
    element = _now("4242", array_job_id=4200, array_task_id=7)
    slurm = _Scheduler(element, result=result)
    slurm.live["4200_7"] = element
    journal = records.Journal(str(tmp_path / "actions" / "kills_gpu_R1.jsonl"))
    try:
        decisions = _execute([_observation(jobid=first), _observation(jobid=then)], slurm,
                             journal=lambda one: journal.write(one.to_dict()))
    finally:
        journal.close()
    attempt = decisions[0].attempt
    assert [(row["jobid"], row["repeats"]) for row in records.read_jsonl(journal.path)] == [
        (first, ""), (first, ""), (then, attempt)]
    db = load_store.connect(str(tmp_path / "idle.sqlite3"))
    try:
        assert load_actions.load_file(db, journal.path) == 2
        assert db.execute("SELECT jobid, status, outcome, attempt FROM job_actions"
                          ).fetchall() == [(first,) + stored + (attempt,)]
    finally:
        db.close()


def test_slurm_is_asked_again_after_the_re_measurement(monkeypatch):
    _problems(monkeypatch)

    class Requeued(_Scheduler):
        def jobs(self, jobids):
            wanted = list(jobids)
            self.asked.append(wanted)
            start = 1_790_000_000 if len(self.asked) == 1 else 1_790_009_999
            return {j: _now(jobid=j, start=start) for j in wanted}

    slurm = Requeued()
    decisions = _execute([_observation(jobid="1")], slurm)
    assert decisions[0].status == vocabulary.SKIPPED
    assert "requeued or restarted" in decisions[0].detail
    assert slurm.cancelled == [] and slurm.asked == [["1"], ["1"]]


def _listed():
    return _Proc(stdout=json.dumps({"jobs": [_squeue_entry(jobid=1)]}))


def _asked_again(calls, final):
    """The real Scheduler on a runner whose squeue lists job 1, except that ``final`` is the
    answer to the lookup after the re-measurement; scancel is recorded and exits 0."""
    answers = iter([_listed(), final, _listed()])

    def run(argv, **kw):
        calls.append(argv[0])
        if argv[0] == "scancel":
            return _Proc()
        if argv[0] != "squeue":
            raise AssertionError("ran %r" % (argv,))
        answer = next(answers)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    return scheduler.Scheduler(run=run, sleep=lambda s: None, attempts=1)


def test_a_candidate_slurm_still_lists_after_the_re_measurement_is_canceled():
    calls, measured = [], []
    _execute([_observation(jobid="1")], _asked_again(calls, _listed()),
             recheck=lambda record, labels: measured.append(record["jobid"]) or _fresh())
    assert measured == ["1"] and calls == ["squeue", "squeue", "scancel", "squeue"]


@pytest.mark.parametrize("final", [
    _Proc(1, stderr="slurm_load_jobs error: Unable to contact slurm controller"),
    _Proc(stdout="not json"),
    _Proc(stdout=json.dumps({"jobs": [{"job_state": ["RUNNING"]}]})),
    OSError("squeue: not found"),
    subprocess.TimeoutExpired("squeue", 60),
    _Proc(stdout=json.dumps({"jobs": [dict(_squeue_entry(jobid=1),
                                           job_state=["RUNNING", None])]})),
    _Proc(stdout=json.dumps({"jobs": [dict(_squeue_entry(jobid=1),
                                           start_time={"set": "true",
                                                       "number": 1_790_000_000})]})),
], ids=["unreachable", "unreadable", "unreadable-entry", "not-started", "timed-out",
        "null-state", "text-set"])
def test_squeue_failing_after_the_re_measurement_refuses_the_cancellation(final):
    calls, measured = [], []
    decided, = _execute([_observation(jobid="1")], _asked_again(calls, final),
                        recheck=lambda record, labels: measured.append(record["jobid"])
                        or _fresh())
    assert measured == ["1"] and calls == ["squeue", "squeue"]
    assert (decided.status, decided.outcome, decided.detail) == (
        vocabulary.SKIPPED, vocabulary.SKIPPED, kill_jobs.SLURM_UNKNOWN)


def _judged_snapshot(**over):
    return json.dumps(judged_health(**over))


def _cut_short(*keys):
    snapshot = judged_health()
    for key in keys:
        del snapshot[key]
    return json.dumps(snapshot)


UNPROVEN = "which the gate's checks read, so it cannot be judged again"

IDENTITY_ONLY = json.dumps({"run_id": "R1", "partition": "gpu", "window": "180m",
                            "healthy": True, "swept_at": records.utcnow(), "reasons": [],
                            "judged_labels": ["wasteful"]})


def _decided_from_files(tmp_path, monkeypatch, health, observations=None):
    """decide_one, executing, on an artifact of ``observations`` with ``health`` as its snapshot file."""
    slurm = _Scheduler(_now("1"), _now("2"))
    monkeypatch.setattr(kill_jobs, "Scheduler", lambda: slurm)
    monkeypatch.setattr(kill_jobs.status_page, "live_block", lambda partition, bounds: None)
    artifact = _artifact(tmp_path, observations or [_observation(jobid="1")])
    (tmp_path / "idle.round.json").write_text(json.dumps(round_record()))
    snapshot = tmp_path / "idle_gpu.health.json"
    if health is None:
        snapshot.mkdir()
    else:
        snapshot.write_text(health)
    _status, written = kill_jobs.decide_one(artifact, str(tmp_path), execute=True,
                                            recheck=_still_idle,
                                            store=str(tmp_path / "idle.sqlite3"))
    return slurm, [(row["status"], row["outcome"], row["detail"])
                   for row in records.read_jsonl(written)]


def test_a_candidate_whose_snapshot_reads_healthy_is_canceled(tmp_path, monkeypatch):
    slurm, rows = _decided_from_files(tmp_path, monkeypatch, _judged_snapshot())
    assert slurm.cancelled == ["1"]
    assert [row[:2] for row in rows] == [("failed", "attempted"), ("done", "confirmed")]


def test_a_snapshot_that_cannot_be_looked_up_lets_no_loaded_copy_stand_in(tmp_path, monkeypatch,
                                                                          stat_fails):
    (tmp_path / "idle_gpu.health.json.last").write_text(_judged_snapshot())
    stat_fails(tmp_path / "idle_gpu.health.json")
    slurm, rows = _decided_from_files(
        tmp_path, monkeypatch, _judged_snapshot(healthy=False, reasons=["coverage too low"]))
    assert slurm.cancelled == []
    assert [row[:2] for row in rows] == [("skipped", "skipped")]
    assert _names_the_snapshot(tmp_path, rows[0][2]) and "Input/output error" in rows[0][2]


def _names_the_snapshot(tmp_path, detail):
    return (detail.startswith("the health snapshot %s could not be looked up or read ("
                              % (tmp_path / "idle_gpu.health.json"))
            and detail.endswith("), so nothing may be canceled on it"))


@pytest.mark.parametrize("over,said", [
    (dict(partition="other"),
     "the health snapshot is of partition other, but these jobs were observed in partition gpu"),
    (dict(run_id="R0"), "the health snapshot is of run R0, but these jobs were observed in run R1"),
], ids=["same-run-other-partition", "other-run"])
def test_a_snapshot_of_another_run_or_partition_cancels_nothing(tmp_path, monkeypatch, over,
                                                                 said):
    slurm, rows = _decided_from_files(tmp_path, monkeypatch, _judged_snapshot(**over))
    assert slurm.cancelled == [] and slurm.asked == []
    assert rows == [("skipped", "skipped", said)]


@pytest.mark.parametrize("second,said", [
    (dict(partition="other"), "run R1 in partition gpu and run R1 in partition other"),
    (dict(run_id="R2"), "run R1 in partition gpu and run R2 in partition gpu"),
], ids=["two-partitions", "two-runs"])
def test_observations_of_several_runs_or_partitions_cancel_nothing(tmp_path, monkeypatch,
                                                                   second, said):
    slurm, rows = _decided_from_files(tmp_path, monkeypatch, _judged_snapshot(),
                                      [_observation(jobid="1"), _observation(jobid="2", **second)])
    assert slurm.cancelled == [] and slurm.asked == []
    assert [row[:2] for row in rows] == [("skipped", "skipped")] * 2
    assert rows[0][2] == kill_jobs.MIXED % said


def test_observations_with_more_confirmed_jobs_than_the_snapshot_counts_cancel_nothing(
        tmp_path, monkeypatch):
    slurm, rows = _decided_from_files(tmp_path, monkeypatch, _judged_snapshot(),
                                      [_observation(jobid="1"), _observation(jobid="2")])
    assert slurm.cancelled == [] and slurm.asked == []
    assert rows == [("skipped", "skipped", kill_jobs.UNCOUNTED % (2, "wasteful",
                                                                  "qualified_jobs", 1))] * 2


@pytest.mark.parametrize("labels,column,counted", [
    (["wasteful"], "qualified_jobs", None),
    (["gpu-wasteful"], "gpu_qualified_jobs", 1),
    (["wasteful", "gpu-wasteful"], "either_qualified_jobs", 2),
], ids=["wasteful", "gpu-wasteful", "both"])
def test_the_confirmed_jobs_counted_are_those_of_the_labels_acted_on(labels, column, counted):
    observed = [_observation(jobid="1"), _observation(jobid="1"),
                _observation(jobid="2", qualified=False, gpu_qualified=True)]
    health = judged_health(gpu_wasteful_jobs=1, gpu_qualified_jobs=0)
    said = kill_jobs.uncounted(observed, health, labels)
    assert said == (None if counted is None else kill_jobs.UNCOUNTED % (
        counted, " or ".join(labels), column, health[column]))


def test_observations_that_name_no_run_cancel_nothing(tmp_path, monkeypatch):
    slurm, rows = _decided_from_files(tmp_path, monkeypatch, _judged_snapshot(),
                                      [_observation(jobid="1", run_id="")])
    assert slurm.cancelled == [] and slurm.asked == []
    assert rows == [("skipped", "skipped", kill_jobs.UNNAMED)]


def test_skipping_the_gate_does_not_lift_the_match_of_run_and_partition():
    for over, said in ((dict(run_id="R0"), "is of run R0"),
                       (dict(partition="other"), "is of partition other")):
        assert said in kill_jobs.health_block(judged_health(**over), skip=True, run_id="R1",
                                              partition="gpu")
    assert kill_jobs.health_block(judged_health(), skip=True, run_id="R1",
                                  partition="gpu") is None
    assert kill_jobs.health_block(_swept(), skip=True, run_id="R1", partition="gpu") is None


@pytest.mark.parametrize("health,said", [
    (IDENTITY_ONLY, UNPROVEN),
    (_cut_short("disrupted_nodes"), "the snapshot has no disrupted_nodes, " + UNPROVEN),
    (_cut_short("history_median", "history_runs"),
     "the snapshot has no history_runs, history_median, " + UNPROVEN),
    (_judged_snapshot(measured_ok=False, measure_problem="Prometheus did not answer"),
     "the sweep measured none of this partition's jobs: Prometheus did not answer"),
    (_judged_snapshot(slurm_ok=False),
     "scontrol ping failed during the sweep, so slurmctld state is unknown"),
    (_judged_snapshot(judged_labels=["wasteful", "idle"]),
     "the snapshot was judged for 'idle', which the gate does not know"),
    (_judged_snapshot(classified_jobs=0),
     "the snapshot is malformed: measured_jobs is 10, more than classified_jobs (0); the "
     "snapshot is malformed: either_qualified_jobs is 1, more than classified_jobs (0)"),
    (_judged_snapshot(power_gpus=0, zero_power_gpus=3),
     "the snapshot is malformed: zero_power_gpus is 3, more than power_gpus (0)"),
    (_judged_snapshot(nodes_with_jobs=0, silent_nodes=["n9"], silent_node_count=1),
     "the snapshot is malformed: silent_node_count is 1, more than nodes_with_jobs (0)"),
], ids=["identity-only", "no-disrupted-count", "no-history", "unmeasured", "slurm-down",
        "unknown-label", "none-classified", "dark-gpus-uncounted", "silent-nodes-unbusy"])
def test_a_snapshot_that_reads_healthy_but_the_gate_would_refuse_cancels_nothing(
        tmp_path, monkeypatch, health, said):
    slurm, rows = _decided_from_files(tmp_path, monkeypatch, health)
    [(status, outcome, detail)] = rows
    assert (status, outcome) == ("skipped", "skipped")
    assert detail.startswith(kill_jobs.CHECKED_AGAIN % "") and said in detail
    assert slurm.cancelled == [] and slurm.asked == []


@pytest.mark.parametrize("health,said", [
    ('{"healthy": true, "run_id": "R1",', "JSONDecodeError: "),
    ("", "JSONDecodeError: "),
    (None, "IsADirectoryError: "),
    ('"healthy"', "it holds JSON that is not an object"),
    ('["healthy"]', "it holds JSON that is not an object"),
], ids=["malformed", "empty", "unreadable", "text", "list"])
def test_a_health_snapshot_that_cannot_be_read_refuses_every_cancellation_and_says_why(
        tmp_path, monkeypatch, health, said):
    slurm, rows = _decided_from_files(tmp_path, monkeypatch, health)
    [(status, outcome, detail)] = rows
    assert (status, outcome) == ("skipped", "skipped")
    assert _names_the_snapshot(tmp_path, detail) and said in detail
    assert slurm.cancelled == [] and slurm.asked == []


def test_a_missing_health_snapshot_still_refuses_as_none(tmp_path, monkeypatch):
    slurm = _Scheduler(_now("1"))
    monkeypatch.setattr(kill_jobs, "Scheduler", lambda: slurm)
    monkeypatch.setattr(kill_jobs.status_page, "live_block", lambda partition, bounds: None)
    artifact = _artifact(tmp_path, [_observation(jobid="1")])
    _status, written = kill_jobs.decide_one(artifact, str(tmp_path), execute=True,
                                            recheck=_still_idle,
                                            store=str(tmp_path / "idle.sqlite3"))
    [row] = records.read_jsonl(written)
    assert row["detail"].startswith("no health snapshot for this sweep")
    assert slurm.cancelled == []


@pytest.mark.parametrize("flag", ["false", "true", 1, 0, None, {"ok": True}],
                         ids=["text-false", "text-true", "one", "zero", "null", "object"])
def test_a_health_flag_that_is_not_true_or_false_refuses_every_cancellation(tmp_path,
                                                                            monkeypatch, flag):
    slurm, rows = _decided_from_files(tmp_path, monkeypatch, _judged_snapshot(healthy=flag))
    assert rows == [("skipped", "skipped", "health snapshot is malformed: its healthy flag is "
                     "%s, not true or false, so it cannot say that the round was healthy"
                     % json.dumps(flag))]
    assert slurm.cancelled == [] and slurm.asked == []


@pytest.mark.parametrize("over,said", [
    (dict(healthy="false"), 'healthy is "false", not true or false'),
    (dict(healthy=1), "healthy is 1, not true or false"),
    (dict(identity_ok="yes"), 'identity_ok is "yes", not true or false'),
    (None, "not a JSON object"),
], ids=["text-healthy", "one-healthy", "text-identity", "list"])
def test_a_health_snapshot_with_a_flag_that_is_not_true_or_false_is_not_stored(tmp_path, capsys,
                                                                               over, said):
    snapshot = json.loads(_judged_snapshot(identity_ok=True))
    path = tmp_path / "idle_gpu.health.json"
    path.write_text(json.dumps([snapshot] if over is None else dict(snapshot, **over)))
    store = str(tmp_path / "idle.sqlite3")
    assert load_actions.main([str(path), "--db", store]) == 1
    assert path.exists(), "the file is left unloaded"
    assert said in capsys.readouterr().err
    db = load_sqlite.connect(store)
    try:
        assert db.execute("SELECT COUNT(*) FROM sweep_health").fetchone()[0] == 0
    finally:
        db.close()


def test_a_health_snapshot_whose_counts_contradict_each_other_is_not_stored(tmp_path, capsys):
    path = tmp_path / "idle_gpu.health.json"
    path.write_text(_judged_snapshot(classified_jobs=0))
    store = str(tmp_path / "idle.sqlite3")
    assert load_actions.main([str(path), "--db", store]) == 1
    assert path.exists(), "the file is left unloaded"
    assert ("measured_jobs is 10, more than classified_jobs (0)"
            in capsys.readouterr().err)
    db = load_sqlite.connect(store)
    try:
        assert db.execute("SELECT COUNT(*) FROM sweep_health").fetchone()[0] == 0
    finally:
        db.close()


def test_a_heterogeneous_component_is_refused_as_one(monkeypatch):
    _problems(monkeypatch)
    slurm = _Scheduler(_now(jobid="7"))
    decisions = _execute([_observation(jobid="7+1")], slurm)
    assert decisions[0].detail == kill_jobs.HETEROGENEOUS and slurm.cancelled == []


def test_a_job_whose_nodes_cannot_be_listed_is_not_canceled(monkeypatch):
    _problems(monkeypatch)
    monkeypatch.setattr(kill_jobs, "expand_nodelist", lambda nodelist, timeout=None: ())
    slurm = _Scheduler(_now(jobid="1", nodelist="n[1-2]"))
    decisions = _execute([_observation(jobid="1")], slurm)
    assert "could not be listed" in decisions[0].detail and slurm.cancelled == []


def test_a_health_snapshot_of_another_run_blocks_the_round():
    health = {"healthy": True, "run_id": "R0", "window": "180m"}
    assert "of run R0, but these jobs were observed in run R1" in kill_jobs.health_block(
        health, run_id="R1")


def test_each_round_writes_its_own_decision_file(tmp_path):
    first = kill_jobs.decisions_path(str(tmp_path), "gpu", "2026-09-01T00:00:00Z")
    second = kill_jobs.decisions_path(str(tmp_path), "gpu", "2026-09-01T00:00:00Z")
    assert first != second
    assert os.path.basename(first).startswith("kills_gpu_20260901T000000Z_")


def test_each_notice_is_on_disk_before_the_next_user_is_mailed(tmp_path, monkeypatch):
    from sgpu.sweep import settings
    decisions = kill_jobs.decide([_observation(jobid="1", user="alice"),
                                  _observation(jobid="2", user="bob")], spare=[])
    grouped = user_group.group(decisions, batch="2026-08-12T20:00:00Z")
    sent = []

    def send(message, execute=False):
        if sent:
            raise ConnectionError("the mail relay went away")
        sent.append(message["To"])
        return "done", ""

    monkeypatch.setattr(email_user, "send", send)
    with pytest.raises(ConnectionError):
        email_user.send_recorded(grouped, {"alice": "a@example.edu", "bob": "b@example.edu"},
                                 str(tmp_path / "notices"), str(tmp_path / "actions"),
                                 mode=settings.EXECUTE)
    rows = [json.loads(line) for path in (tmp_path / "actions").glob("email_*.jsonl")
            for line in path.read_text().splitlines()]
    assert [(row["user"], row["status"], row["outcome"]) for row in rows] == [
        ("alice", "failed", "sending"), ("alice", "done", ""), ("bob", "failed", "sending"),
        ("bob", "failed", "unknown")]
    assert email_user.sent_before(str(tmp_path / "actions"), "2026-08-12T20:00:00Z")


def test_a_second_records_file_for_one_batch_never_replaces_the_first(tmp_path):
    first = email_user.records_path(str(tmp_path), "2026-08-12T20:00:00Z")
    open(first, "w").close()
    second = email_user.records_path(str(tmp_path), "2026-08-12T20:00:00Z")
    assert first.endswith("email_20260812T200000Z.jsonl")
    assert second.endswith("email_20260812T200000Z-1.jsonl")


def _unusable_directory(tmp_path, case):
    """An output directory of ``case``, and why a step cannot write into it."""
    if case == "a file":
        path = tmp_path / "taken"
        path.write_text("")
        return path, "%s is not a directory" % path
    path = locked_directory(tmp_path)
    return path, "the directory %s is not writable by you" % path


def _kills_file(tmp_path):
    decided = kill_jobs.decide([_observation()], spare=[])
    path = tmp_path / "kills.jsonl"
    path.write_text("".join(json.dumps(one.to_dict()) + "\n" for one in decided))
    return str(path)


@pytest.mark.parametrize("case", ["a file", "a locked directory"])
def test_group_users_refuses_an_output_directory_it_cannot_write(tmp_path, capsys, case):
    out, why = _unusable_directory(tmp_path, case)
    assert user_group.main([_kills_file(tmp_path), "--out", str(out),
                            "--batch", "2026-08-12T20:00:00Z"]) == 2
    assert ("user-group: cannot write into --out %s: %s. Nothing was grouped." % (out, why)
            in capsys.readouterr().err)


def test_group_users_makes_a_missing_output_directory(tmp_path):
    out = tmp_path / "absent" / "deeper"
    assert user_group.main([_kills_file(tmp_path), "--out", str(out),
                            "--batch", "2026-08-12T20:00:00Z"]) == 0
    assert [p.name for p in out.iterdir()] == ["usergroup_20260812T200000Z.json"]


def test_group_users_reports_a_write_that_fails_as_an_error(tmp_path, monkeypatch, capsys):
    def failing(path, text, mode=None):
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(user_group, "write_atomic", failing)
    out = tmp_path / "actions"
    assert user_group.main([_kills_file(tmp_path), "--out", str(out),
                            "--batch", "2026-08-12T20:00:00Z"]) == 1
    assert ("user-group: cannot write the grouping into %s: Input/output error" % out
            in capsys.readouterr().err)


@pytest.mark.parametrize("flag", ["--out", "--notices"])
@pytest.mark.parametrize("case", ["a file", "a locked directory"])
def test_email_users_refuses_a_directory_it_cannot_write_before_it_composes(
        tmp_path, monkeypatch, capsys, flag, case):
    monkeypatch.setenv("SGPU_SWEEP_MAIL_DOMAIN", "example.edu")
    sent = []
    monkeypatch.setattr(email_user, "send", lambda message, execute=False:
                        sent.append(message["To"]) or ("done", ""))
    bad, why = _unusable_directory(tmp_path, case)
    good = tmp_path / "good"
    places = {"--out": str(good), "--notices": str(good)}
    places[flag] = str(bad)
    grouping = _grouping_file(tmp_path, "2026-08-12T20:00:00Z")
    assert email_user.main([grouping, "--out", places["--out"],
                            "--notices", places["--notices"]]) == 2
    assert ("email-user: cannot write into %s %s: %s. Nothing was composed or sent."
            % (flag, bad, why) in capsys.readouterr().err)
    assert sent == []
    assert not good.exists()


def test_email_users_makes_missing_output_directories(tmp_path, monkeypatch):
    monkeypatch.setenv("SGPU_SWEEP_MAIL_DOMAIN", "example.edu")
    out, notices = tmp_path / "absent" / "records", tmp_path / "absent" / "notices"
    grouping = _grouping_file(tmp_path, "2026-08-12T20:00:00Z")
    assert email_user.main([grouping, "--out", str(out), "--notices", str(notices)]) == 0
    assert [p.suffix for p in out.iterdir()] == [".jsonl"]
    assert [p.suffix for p in notices.iterdir()] == [".eml"]


def test_the_execute_path_applies_the_configured_allowlist(monkeypatch):
    _problems(monkeypatch)
    slurm = _Scheduler(_now(jobid="1"), _now(jobid="2", partition="other"))
    allowed = kill_jobs.decide([_observation(jobid="1")], execute=True, scheduler=slurm,
                               recheck=_still_idle)
    refused = kill_jobs.decide([_observation(jobid="2", partition="other")], execute=True,
                               scheduler=slurm, recheck=_still_idle)
    assert allowed[0].status == vocabulary.DONE
    assert refused[0].status == vocabulary.SKIPPED and "kill.only" in refused[0].detail
    assert slurm.cancelled == ["1"]


def _round_decided(tmp_path, monkeypatch, verdict, health=None, **kw):
    slurm = _Scheduler(_now("1"))
    monkeypatch.setattr(kill_jobs.status_page, "live_block", lambda partition, bounds: None)
    _status, written = kill_jobs.decide_records(
        [_observation(jobid="1")], judged_health() if health is None else health, str(tmp_path),
        execute=True, scheduler=slurm, recheck=_still_idle,
        store=str(tmp_path / "idle.sqlite3"), verdict=verdict, **kw)
    return slurm, [(row["status"], row["detail"]) for row in records.read_jsonl(written)]


@pytest.mark.parametrize("verdict,kw,said", [
    (None, {}, "no round decision for this sweep: canceling requires one, so that a round "
               "nobody judged cannot be acted on"),
    (round_record(healthy="yes"), {}, 'the round decision is malformed: healthy is "yes", not '
                                      "true or false"),
    (round_record(run_id="R0"), {"run_id": "R1"},
     "the round decision is of run R0, not of run R1"),
    (round_record(healthy=False, reasons=["slurm down", "no history"]), {},
     "round gate refused: slurm down; no history"),
    (round_record(), {"run_id": "R1"}, None),
    (round_record(run_id="R0"), {}, None),
    (None, {"skip": True}, None),
    (round_record(healthy=False, reasons=["slurm down"]), {"skip": True}, None),
], ids=["none", "malformed", "other-run", "unhealthy", "healthy", "run-not-asked", "skip-none",
        "skip-unhealthy"])
def test_round_block_says_why_a_round_decision_stops_every_cancellation(verdict, kw, said):
    assert kill_jobs.round_block(verdict, **kw) == said


def test_an_unhealthy_round_decision_cancels_nothing_whatever_the_partition_says(
        tmp_path, monkeypatch):
    slurm, rows = _round_decided(tmp_path, monkeypatch,
                                 round_record(healthy=False, reasons=["slurm down"]))
    assert slurm.cancelled == [] and slurm.asked == []
    assert rows and all(detail.startswith("round gate refused:") for _, detail in rows)


def test_a_refused_partition_gives_its_reason_before_the_rounds(tmp_path, monkeypatch):
    slurm, rows = _round_decided(
        tmp_path, monkeypatch, round_record(healthy=False, reasons=["slurm down"]),
        health=judged_health(healthy=False, reasons=["coverage too low"]))
    assert slurm.cancelled == []
    assert rows == [("skipped", "health gate refused: coverage too low")]


def test_a_round_without_a_decision_cancels_nothing_and_says_so(tmp_path, monkeypatch):
    slurm, rows = _round_decided(tmp_path, monkeypatch, None)
    assert slurm.cancelled == []
    assert rows == [("skipped", kill_jobs.NO_ROUND)]


def test_a_healthy_round_decision_lets_a_healthy_partition_be_canceled(tmp_path, monkeypatch):
    slurm, _rows = _round_decided(tmp_path, monkeypatch, round_record())
    assert slurm.cancelled == ["1"]


@pytest.mark.parametrize("name", ["idle.round.json", "idle.round.json.last"])
def test_decide_one_finds_the_round_record_beside_the_artifact_under_both_names(
        tmp_path, monkeypatch, name):
    slurm = _Scheduler(_now("1"))
    monkeypatch.setattr(kill_jobs, "Scheduler", lambda: slurm)
    monkeypatch.setattr(kill_jobs.status_page, "live_block", lambda partition, bounds: None)
    artifact = _artifact(tmp_path, [_observation(jobid="1")])
    (tmp_path / "idle_gpu.health.json").write_text(_judged_snapshot())
    for refused in (True, False):
        (tmp_path / name).write_text(json.dumps(
            round_record(healthy=not refused, reasons=["slurm down"] * refused)))
        _status, written = kill_jobs.decide_one(artifact, str(tmp_path), execute=True,
                                                recheck=_still_idle,
                                                store=str(tmp_path / "idle.sqlite3"))
        rows = records.read_jsonl(written)
        if refused:
            assert slurm.cancelled == []
            assert [row["detail"] for row in rows] == ["round gate refused: slurm down"]
    assert slurm.cancelled == ["1"]


def test_skipped_reasons_sorts_the_skipped_users_into_three_lists():
    def skipped(user, detail):
        return decision.Decision(jobid="1", action="email", status="skipped", decided_at="T",
                                 user=user, detail=detail)

    sent = decision.Decision(jobid="2", action="email", status="done", decided_at="T",
                             user="erin", detail="")
    assert email_user.skipped_reasons([
        skipped("carol", email_user.NO_ADDRESS + "carol"),
        skipped("bob", "outside [mail.only]"),
        skipped("alice", email_user.HELD + "round gate refused run R1: slurm down"),
        skipped("alice", email_user.HELD + "run R1 has no round decision"),
        sent]) == (["carol"], ["bob"], ["alice"])


def test_a_held_job_is_recorded_skipped_before_the_allowlist_and_left_out_of_the_notice(
        tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(email_user, "send", lambda message, execute=False: sent.append(message))
    decided = kill_jobs.decide([_observation(jobid="1"), _observation(jobid="2")], spare=[])
    done = dataclasses.replace(decided[1], status=vocabulary.DONE)
    grouped = user_group.group([decided[0], done], "B1")
    held = {("R1", "gpu"): email_user.HELD + "round gate refused run R1: slurm down"}
    gate = settings.Gate(stage="mail", only=settings.Selector(partitions=["other"]))

    rows = email_user.notify(grouped, {"alice": "a@example.edu"}, str(tmp_path), mode="test",
                             gate=gate, source="decided", held=held)

    by_job = {row.jobid: row for row in rows}
    assert by_job["1"].status == vocabulary.SKIPPED
    assert by_job["1"].detail == email_user.HELD + "round gate refused run R1: slurm down"
    assert "no [mail.only] entry matches" in by_job["2"].detail
    assert sent == []


def _partly_idle(**record):
    return dict(_observation(), gpus_alloc=4, **record)


def test_a_job_with_part_of_its_gpus_idle_is_refused_without_a_re_measurement():
    measured = []
    slurm = _Scheduler(_now(gpus=4))
    decision = _execute([_partly_idle(gpus_idle=3)], slurm,
                        recheck=lambda record, labels: measured.append(record) or _fresh())[0]
    reason = "3 of 4 GPUs are idle; a job that uses part of its GPUs is not canceled"
    assert decision.status == vocabulary.SKIPPED and decision.detail == reason
    assert decision.to_dict()["detail"] == reason
    assert measured == [] and slurm.cancelled == []


@pytest.mark.parametrize("record", [_partly_idle(gpus_idle=4), _partly_idle(gpus_idle=None),
                                    _partly_idle()])
def test_a_job_with_every_gpu_idle_or_no_idle_count_passes_the_partial_check(record):
    measured = []
    slurm = _Scheduler(_now(gpus=4))
    decision = _execute([record], slurm,
                        recheck=lambda record, labels: measured.append(record) or _fresh())[0]
    assert "GPUs are idle" not in decision.detail
    assert len(measured) == 1 and slurm.cancelled == ["100"]
