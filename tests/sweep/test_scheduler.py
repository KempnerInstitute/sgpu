import json
import subprocess

import pytest

from sgpu.sweep import scheduler


class _Proc:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode, self.stdout, self.stderr = returncode, stdout, stderr


def _entry(jobid=100, state=("RUNNING",), **over):
    entry = {"job_id": jobid, "job_state": list(state), "user_name": "alice",
             "account": "lab", "partition": "gpu",
             "start_time": {"set": True, "infinite": False, "number": 1_790_000_000},
             "node_count": {"set": True, "infinite": False, "number": 2},
             "nodes": "n[1-2]", "tres_alloc_str": "cpu=16,mem=128G,node=2,gres/gpu=8",
             "array_job_id": {"set": True, "number": 0},
             "array_task_id": {"set": False, "number": 0},
             "het_job_id": {"set": True, "number": 0}}
    entry.update(over)
    return entry


def _answering(*payloads, calls=None):
    replies = iter(payloads)

    def run(argv, **kw):
        if calls is not None:
            calls.append((argv, kw))
        reply = next(replies)
        if isinstance(reply, BaseException):
            raise reply
        return reply

    return run


def _jobs(*entries):
    return _Proc(0, stdout=json.dumps({"jobs": list(entries)}))


def test_a_current_data_parser_entry_is_read_field_by_field():
    job = scheduler.job_from(_entry())
    assert job == scheduler.JobNow(jobid="100", states=("RUNNING",), user="alice",
                                   account="lab", partition="gpu", start=1_790_000_000,
                                   nodes=2, nodelist="n[1-2]", gpus=8, cpus=16)
    assert job.running and not job.heterogeneous and job.target == "100"


@pytest.mark.parametrize("detail,kept", [
    (["gpu:h100:4(IDX:0-3)", "gpu:h100:4(IDX:0-3)"],
     ("gpu:h100:4(IDX:0-3)", "gpu:h100:4(IDX:0-3)")),
    (["gpu:h100:4(IDX:0-3)", None], ("gpu:h100:4(IDX:0-3)", "")),
    (["gpu:h100:4(IDX:0-3)", {"gpu": 4}], ()),
    ("gpu:h100:4(IDX:0-3)", ()),
    (None, ()),
], ids=["per-node", "node-without-gres", "unknown-entry", "not-a-list", "absent"])
def test_gres_detail_is_kept_only_as_one_string_per_node(detail, kept):
    assert scheduler.job_from(_entry(gres_detail=detail)).gres_detail == kept


def test_an_older_data_parser_with_plain_numbers_is_read_too():
    job = scheduler.job_from({"job_id": 7, "job_state": "RUNNING", "user_name": "bob",
                              "start_time": 5, "node_count": 1, "array_job_id": 0,
                              "array_task_id": None, "het_job_id": 0})
    assert (job.jobid, job.states, job.start, job.nodes, job.array_task_id) == \
        ("7", ("RUNNING",), 5, 1, None)


def test_no_value_markers_are_unknown_not_numbers():
    job = scheduler.job_from(_entry(start_time={"set": False, "number": 0},
                                    array_task_id=4294967294))
    assert job.start is None and job.array_task_id is None


def test_an_entry_without_a_valid_job_id_describes_no_job():
    assert scheduler.job_from({"job_state": ["RUNNING"]}) is None
    assert scheduler.job_from({"job_id": True}) is None
    assert scheduler.job_from({"job_id": 0, "job_state": ["RUNNING"]}) is None


def test_gpu_count_comes_from_the_allocated_tres_total():
    assert scheduler.job_from(_entry(tres_alloc_str="gres/gpu:h100=4,gres/gpu=4")).gpus == 4
    assert scheduler.job_from(_entry(tres_alloc_str="cpu=4,mem=8G")).gpus == 0


@pytest.mark.parametrize("states,running", [
    (("RUNNING",), True),
    (("PENDING",), False),
    (("RUNNING", "COMPLETING"), False),
    (("RUNNING", "REQUEUED"), False),
    ((), False),
])
def test_only_a_settled_running_job_counts_as_running(states, running):
    assert scheduler.JobNow(jobid="1", states=states).running is running


def test_an_array_element_targets_its_index_and_a_plain_job_its_id():
    element = scheduler.job_from(_entry(jobid=4242,
                                        array_job_id={"set": True, "number": 4200},
                                        array_task_id={"set": True, "number": 7}))
    assert element.target == "4200_7"
    assert scheduler.JobNow(jobid="5").target == "5"


UNSET = {"set": False, "infinite": False, "number": 0}


@pytest.mark.parametrize("array_job_id,array_task_id,target", [
    ({"set": True, "number": 0}, UNSET, "100"),
    (0, None, "100"),
    ({"set": True, "number": 4200}, {"set": True, "number": 7}, "4200_7"),
    ({"set": True, "number": 100}, {"set": True, "number": 0}, "100_0"),
    ({"set": True, "number": 100}, {"set": True, "number": 9}, "100_9"),
], ids=["plain", "plain-older-parser", "element", "element-index-0", "last-element"])
def test_a_complete_array_identity_names_exactly_one_job(array_job_id, array_task_id, target):
    job = scheduler.job_from(_entry(array_job_id=array_job_id, array_task_id=array_task_id))
    assert job.target == target
    assert scheduler.Scheduler().cancel_argv(job)[-1] == target


def _refusing(argv, **kw):
    raise AssertionError("ran %r" % (argv,))


@pytest.mark.parametrize("over,missing", [
    ({"array_job_id": {"set": True, "number": 100}, "array_task_id": UNSET}, ()),
    ({"array_job_id": {"set": True, "number": 100}, "array_task_id": 4294967294}, ()),
    ({"array_job_id": {"set": True, "number": 100},
      "array_task_id": {"set": True, "infinite": True, "number": 0}}, ()),
    ({"array_job_id": {"set": True, "number": 100}}, ("array_task_id",)),
    ({"array_job_id": {"set": True, "number": 0}, "array_task_id": {"set": True, "number": 9}},
     ()),
    ({"array_job_id": UNSET}, ()),
    ({}, ("array_job_id",)),
], ids=["no-index", "no-value-index", "infinite-index", "index-absent", "index-without-array",
        "array-unset", "array-absent"])
def test_an_incomplete_array_identity_has_no_target_and_builds_no_command(over, missing):
    entry = _entry(**over)
    for key in missing:
        del entry[key]
    job = scheduler.job_from(entry)
    assert job.target == "" and job.array_problem
    assert scheduler.Scheduler().cancel_argv(job) is None
    result = scheduler.Scheduler(run=_refusing).cancel(job)
    assert result.outcome == "failed" and job.array_problem in result.detail


def test_a_bare_array_id_is_never_the_target_of_an_element_without_its_index():
    job = scheduler.JobNow(jobid="100", states=("RUNNING",), array_job_id=100)
    assert job.target == "" and "would cancel every element" in job.array_problem


def test_jobs_asks_for_exactly_the_numeric_ids_with_a_timeout():
    calls = []
    slurm = scheduler.Scheduler(run=_answering(_jobs(_entry(100), _entry(300)), calls=calls),
                                timeout=7)
    found = slurm.jobs(["100", "100", "200", "x; rm -rf /", ""])
    assert list(found) == ["100"], "a job Slurm returns but nobody asked about is ignored"
    argv, kw = calls[0]
    assert argv == ["squeue", "--json", "--jobs=100,200"]
    assert kw["timeout"] == 7 and kw["capture_output"] and kw["text"]


def test_a_scheduler_built_without_a_runner_meets_the_suite_guard():
    slurm = scheduler.Scheduler()
    assert slurm._run is None, "a runner fixed at construction would escape the guard"
    with pytest.raises(AssertionError, match="a test ran the real squeue command"):
        slurm.jobs(["100"])


def test_a_scheduler_built_without_a_runner_uses_subprocess_run_as_it_is_now(monkeypatch):
    slurm = scheduler.Scheduler()
    assert slurm._run is None, "a runner fixed at construction would escape the guard"
    calls = []
    monkeypatch.setattr(subprocess, "run", _answering(_jobs(_entry()), calls=calls))
    assert list(slurm.jobs(["100"])) == ["100"]
    assert calls[0][0] == ["squeue", "--json", "--jobs=100"]


def test_no_ids_asks_nothing():
    assert scheduler.Scheduler(run=_answering()).jobs(["abc"]) == {}


def test_an_ended_job_is_absent_rather_than_a_failure():
    reply = _Proc(1, stderr="slurm_load_jobs error: Invalid job id specified")
    assert scheduler.Scheduler(run=_answering(reply)).jobs(["100"]) == {}


@pytest.mark.parametrize("reply", [
    _Proc(1, stderr="slurm_load_jobs error: Unable to contact slurm controller"),
    _Proc(0, stdout="not json"),
    _Proc(0, stdout=json.dumps({"jobs": "nope"})),
    _Proc(0, stdout=json.dumps(["jobs"])),
    OSError("squeue: not found"),
    subprocess.TimeoutExpired("squeue", 60),
])
def test_a_squeue_that_cannot_answer_is_unknown_not_empty(reply):
    assert scheduler.Scheduler(run=_answering(reply)).jobs(["100"]) is None


def _wrapped(number):
    return {"set": True, "infinite": False, "number": number}


UNREADABLE = [
    pytest.param([{"job_state": ["RUNNING"]}], "entry 1 names no valid job id", id="missing-id"),
    pytest.param([_entry(jobid="abc")], "entry 1 names no valid job id", id="invalid-id"),
    pytest.param([_entry(jobid=0)], "entry 1 names no valid job id", id="zero-id"),
    pytest.param([_entry(jobid=100.9)], "entry 1 names no valid job id", id="fractional-id"),
    pytest.param([_entry(jobid=_wrapped(100.9))], "entry 1 names no valid job id",
                 id="wrapped-fractional-id"),
    pytest.param([_entry(het_job_id=0.5)],
                 "entry 1 gives het_job_id as 0.5, which is not a whole number",
                 id="fractional-het-id"),
    pytest.param([_entry(array_job_id=_wrapped(100), array_task_id=_wrapped(7.9))],
                 'entry 1 gives array_task_id as {"set": true, "infinite": false, "number": 7.9}, '
                 "which is not a whole number", id="wrapped-fractional-index"),
    pytest.param([_entry(300), "100"], "entry 2 is not an object", id="non-object-row"),
    pytest.param([_entry(state=())], "it gives job 100 no state", id="asked-job-without-state"),
    pytest.param([_entry(jobid={"set": "true", "number": 100})], "entry 1 names no valid job id",
                 id="wrapped-id-with-text-set"),
    pytest.param([_entry(), _entry(300, state=("RUNNING", None))],
                 'entry 2 gives job_state as ["RUNNING", null], which is not a list of states',
                 id="other-job-with-null-state"),
]


@pytest.mark.parametrize("entries,said", UNREADABLE)
def test_an_entry_that_cannot_be_read_makes_the_whole_answer_unknown(entries, said):
    slurm = scheduler.Scheduler(run=_answering(_jobs(*entries), _jobs(*entries)))
    assert slurm.jobs(["100"]) is None
    assert slurm.answer(["100"]) == (None, "squeue's answer could not be read: " + said)


MALFORMED = [
    pytest.param("array_task_id", 7.9, id="index-fraction"),
    pytest.param("array_task_id", _wrapped(7.9), id="index-wrapped-fraction"),
    pytest.param("array_job_id", 4200.5, id="array-fraction"),
    pytest.param("array_job_id", _wrapped(4200.5), id="array-wrapped-fraction"),
    pytest.param("het_job_id", 0.5, id="het-fraction"),
    pytest.param("het_job_id", _wrapped(0.5), id="het-wrapped-fraction"),
    pytest.param("het_job_id", float("nan"), id="het-nan"),
    pytest.param("het_job_id", _wrapped(float("inf")), id="het-wrapped-infinity"),
    pytest.param("array_task_id", 7.0, id="index-float"),
    pytest.param("array_task_id", "7", id="index-text"),
    pytest.param("array_task_id", _wrapped("7"), id="index-wrapped-text"),
    pytest.param("array_task_id", True, id="index-bool"),
    pytest.param("array_task_id", -1, id="index-negative"),
    pytest.param("array_task_id", [7], id="index-list"),
    pytest.param("array_task_id", {"set": True}, id="index-set-without-number"),
    pytest.param("start_time", 1_790_000_000.5, id="start-fraction"),
    pytest.param("start_time", _wrapped(1_790_000_000.5), id="start-wrapped-fraction"),
    pytest.param("start_time", "1790000000", id="start-text"),
    pytest.param("start_time", _wrapped("1790000000"), id="start-wrapped-text"),
    pytest.param("start_time", float("inf"), id="start-infinity"),
    pytest.param("start_time", _wrapped(float("inf")), id="start-wrapped-infinity"),
    pytest.param("start_time", float("nan"), id="start-nan"),
    pytest.param("start_time", _wrapped(float("nan")), id="start-wrapped-nan"),
    pytest.param("node_count", 1.5, id="nodes-fraction"),
    pytest.param("node_count", _wrapped(1.5), id="nodes-wrapped-fraction"),
    pytest.param("node_count", "2", id="nodes-text"),
    pytest.param("node_count", _wrapped("2"), id="nodes-wrapped-text"),
    pytest.param("node_count", float("-inf"), id="nodes-negative-infinity"),
    pytest.param("node_count", _wrapped(float("inf")), id="nodes-wrapped-infinity"),
    pytest.param("node_count", float("nan"), id="nodes-nan"),
    pytest.param("node_count", _wrapped(float("nan")), id="nodes-wrapped-nan"),
    pytest.param("array_task_id", {"set": False, "number": "7"}, id="index-unset-text"),
    pytest.param("start_time", {"set": False, "infinite": False, "number": True},
                 id="start-unset-bool"),
    pytest.param("node_count", {"set": True, "infinite": True, "number": 1.5},
                 id="nodes-infinite-fraction"),
    pytest.param("het_job_id", {"set": False, "number": None}, id="het-unset-null"),
]


@pytest.mark.parametrize("field,value", MALFORMED)
def test_a_malformed_numeric_field_makes_the_whole_answer_unreadable(field, value):
    entry = _entry(jobid=4242, array_job_id=_wrapped(4200), array_task_id=_wrapped(7))
    entry[field] = value
    calls = []
    slurm = scheduler.Scheduler(run=_answering(_jobs(entry), calls=calls))
    assert slurm.answer(["4242"]) == (
        None, "squeue's answer could not be read: entry 1 gives %s as %s, which is not a whole "
              "number" % (field, json.dumps(value)))
    assert [argv[0] for argv, _kw in calls] == ["squeue"]


FLAGS = [
    pytest.param("array_task_id", {"set": "false", "number": 7}, id="index-set-text-false"),
    pytest.param("array_task_id", {"set": "true", "infinite": False, "number": 7},
                 id="index-set-text-true"),
    pytest.param("array_task_id", {"set": 1, "number": 7}, id="index-set-one"),
    pytest.param("array_task_id", {"set": None, "number": 7}, id="index-set-null"),
    pytest.param("array_job_id", {"set": [True], "number": 4200}, id="array-set-list"),
    pytest.param("start_time", {"set": True, "infinite": "false", "number": 1_790_000_000},
                 id="start-infinite-text"),
    pytest.param("node_count", {"set": True, "infinite": 0, "number": 2},
                 id="nodes-infinite-zero"),
    pytest.param("het_job_id", {"set": "false", "number": 0}, id="het-set-text"),
]


@pytest.mark.parametrize("field,value", FLAGS)
def test_a_number_whose_set_or_infinite_is_not_true_or_false_makes_the_answer_unreadable(
        field, value):
    entry = _entry(jobid=4242, array_job_id=_wrapped(4200), array_task_id=_wrapped(7))
    entry[field] = value
    calls = []
    slurm = scheduler.Scheduler(run=_answering(_jobs(entry), calls=calls))
    assert slurm.answer(["4242"]) == (
        None, "squeue's answer could not be read: entry 1 gives %s as %s, whose set or "
              "infinite is not true or false" % (field, json.dumps(value)))
    assert [argv[0] for argv, _kw in calls] == ["squeue"]


@pytest.mark.parametrize("state", [
    ["RUNNING", None], ["RUNNING", ""], ["RUNNING", 5], ["RUNNING", ["COMPLETING"]],
    {"current": ["RUNNING"]}, 5, True,
], ids=["null-member", "empty-member", "number-member", "list-member", "object", "number",
        "bool"])
def test_a_state_that_is_not_a_list_of_names_makes_the_answer_unreadable(state):
    entry = dict(_entry(), job_state=state)
    calls = []
    slurm = scheduler.Scheduler(run=_answering(_jobs(entry), calls=calls))
    assert slurm.answer(["100"]) == (
        None, "squeue's answer could not be read: entry 1 gives job_state as %s, which is not "
              "a list of states" % json.dumps(state))
    assert [argv[0] for argv, _kw in calls] == ["squeue"]


@pytest.mark.parametrize("state,read", [("running", ("RUNNING",)), ("", ()), (None, ()),
                                        ([], ()), (["RUNNING", "COMPLETING"],
                                                   ("RUNNING", "COMPLETING"))],
                         ids=["one-name", "empty-name", "null", "empty-list", "two-names"])
def test_a_state_is_read_as_its_names(state, read):
    assert scheduler.job_from(dict(_entry(), job_state=state)).states == read


@pytest.mark.parametrize("unset", [UNSET, {"set": True, "infinite": True, "number": 0},
                                   4294967294, None],
                         ids=["set-false", "infinite", "no-value", "null"])
def test_an_unset_start_time_and_node_count_are_read_as_unknown(unset):
    entry = _entry(start_time=unset, node_count=unset)
    found = scheduler.Scheduler(run=_answering(_jobs(entry))).jobs(["100"])
    assert (found["100"].start, found["100"].nodes) == (None, 0)


@pytest.mark.parametrize("unset", [UNSET, {"set": True, "infinite": True, "number": 0},
                                   4294967294, None, "absent"],
                         ids=["set-false", "infinite", "no-value", "null", "absent"])
def test_an_unset_heterogeneous_job_id_is_a_plain_job(unset):
    entry = _entry()
    if unset == "absent":
        del entry["het_job_id"]
    else:
        entry["het_job_id"] = unset
    found = scheduler.Scheduler(run=_answering(_jobs(entry))).jobs(["100"])
    assert not found["100"].heterogeneous and found["100"].target == "100"


def test_a_job_nobody_asked_about_needs_no_state():
    unasked = dict(_entry(300), job_state=None)
    assert list(scheduler.Scheduler(run=_answering(_jobs(_entry(), unasked))).jobs(["100"])) == [
        "100"]


@pytest.mark.parametrize("sent,first", [
    (_Proc(0), "scancel 100 exited 0"),
    (subprocess.TimeoutExpired("scancel", 60),
     "scancel 100 did not answer within 60s, so Slurm may have accepted it"),
], ids=["exited-0", "timed-out"])
@pytest.mark.parametrize("entries,said", UNREADABLE)
def test_an_answer_that_cannot_be_read_never_confirms_a_cancel(entries, said, sent, first):
    calls = []
    run = _answering(sent, _jobs(*entries), calls=calls)
    result = scheduler.Scheduler(run=run, sleep=lambda s: None, attempts=1, timeout=60).cancel(
        scheduler.job_from(_entry()))
    assert (result.outcome, result.detail) == (
        "attempted", "%s, but Slurm did not show the job canceled (squeue's answer could not be "
                     "read: %s)" % (first, said))
    assert [argv[0] for argv, _kw in calls] == ["scancel", "squeue"]


def test_a_valid_empty_list_after_an_unreadable_answer_confirms_the_cancel():
    run = _answering(_Proc(0), _jobs({"job_state": ["RUNNING"]}), _jobs())
    result = scheduler.Scheduler(run=run, sleep=lambda s: None, attempts=2).cancel(
        scheduler.job_from(_entry()))
    assert (result.outcome, result.detail) == ("confirmed",
                                               "canceled 100; Slurm no longer lists it")


def test_the_cancel_command_carries_every_filter():
    job = scheduler.job_from(_entry())
    assert scheduler.Scheduler().cancel_argv(job) == [
        "scancel", "--state=RUNNING", "--partition=gpu", "--user=alice", "--account=lab", "100"]


def test_a_job_with_no_account_is_cancelled_without_that_filter():
    job = scheduler.JobNow(jobid="9", user="alice", partition="gpu")
    assert "--account=" not in " ".join(scheduler.Scheduler().cancel_argv(job))


@pytest.mark.parametrize("field,value", [
    ("user", "-bob"), ("partition", "gpu --me"), ("account", "lab,other"), ("user", ""),
])
def test_a_filter_value_that_is_not_a_plain_name_refuses_to_build_a_command(field, value):
    job = scheduler.JobNow(**{"jobid": "9", "user": "alice", "partition": "gpu",
                              "account": "lab", field: value})
    assert scheduler.Scheduler().cancel_argv(job) is None
    result = scheduler.Scheduler(run=_answering()).cancel(job)
    assert result.outcome == "failed" and "not a plain Slurm name" in result.detail


def test_a_cancel_is_confirmed_once_the_job_leaves_running():
    calls = []
    run = _answering(_Proc(0), _jobs(_entry(state=("RUNNING",))),
                     _jobs(_entry(state=("CANCELLED",))), calls=calls)
    slept = []
    result = scheduler.Scheduler(run=run, sleep=slept.append, pause=0.5).cancel(
        scheduler.job_from(_entry()))
    assert (result.outcome, result.detail) == ("confirmed", "canceled 100; now CANCELLED")
    assert slept == [0.5]
    assert calls[0][0][0] == "scancel"


def test_a_job_slurm_no_longer_lists_after_the_cancel_is_confirmed():
    run = _answering(_Proc(0), _Proc(1, stderr="Invalid job id specified"))
    result = scheduler.Scheduler(run=run, sleep=lambda s: None).cancel(
        scheduler.job_from(_entry()))
    assert result.outcome == "confirmed" and "no longer lists" in result.detail


def test_a_job_still_running_after_every_check_is_only_attempted():
    run = _answering(_Proc(0), *[_jobs(_entry())] * 3)
    result = scheduler.Scheduler(run=run, sleep=lambda s: None, attempts=3).cancel(
        scheduler.job_from(_entry()))
    assert result.outcome == "attempted" and "now RUNNING" in result.detail


def test_a_confirmation_squeue_cannot_answer_is_only_attempted():
    run = _answering(_Proc(0), OSError("down"), OSError("down"))
    result = scheduler.Scheduler(run=run, sleep=lambda s: None, attempts=2).cancel(
        scheduler.job_from(_entry()))
    assert result.outcome == "attempted" and "could not be asked" in result.detail


def test_a_refused_scancel_is_a_failure_with_what_slurm_said():
    run = _answering(_Proc(1, stderr="scancel: error: Access/permission denied\n"))
    result = scheduler.Scheduler(run=run).cancel(scheduler.job_from(_entry()))
    assert (result.outcome, result.detail) == ("failed",
                                               "scancel: error: Access/permission denied")


def test_a_silent_scancel_failure_still_says_how_it_exited():
    result = scheduler.Scheduler(run=_answering(_Proc(3))).cancel(scheduler.job_from(_entry()))
    assert result.detail == "scancel exited 3"


def test_a_scancel_that_cannot_start_is_a_failure():
    run = _answering(FileNotFoundError("scancel: not found"))
    result = scheduler.Scheduler(run=run).cancel(scheduler.job_from(_entry()))
    assert result.outcome == "failed" and "could not be run" in result.detail


def test_a_scancel_that_did_not_answer_in_time_may_have_canceled_the_job():
    calls = []
    run = _answering(subprocess.TimeoutExpired("scancel", 60), _jobs(_entry()), calls=calls)
    result = scheduler.Scheduler(run=run, sleep=lambda s: None, attempts=1, timeout=60).cancel(
        scheduler.job_from(_entry()))
    assert result.outcome == "attempted"
    assert result.detail == ("scancel 100 did not answer within 60s, so Slurm may have accepted "
                             "it, but Slurm did not show the job canceled (now RUNNING)")
    assert [argv[0] for argv, _kw in calls] == ["scancel", "squeue"]


@pytest.mark.parametrize("signal", [9, 15, 2])
def test_a_scancel_stopped_by_a_signal_may_have_canceled_the_job(signal):
    calls = []
    run = _answering(_Proc(-signal), _jobs(_entry()), calls=calls)
    result = scheduler.Scheduler(run=run, sleep=lambda s: None, attempts=1).cancel(
        scheduler.job_from(_entry()))
    assert result.outcome == "attempted"
    assert result.detail == ("scancel 100 was stopped by signal %d before it answered, so Slurm "
                             "may have accepted it, but Slurm did not show the job canceled (now "
                             "RUNNING)" % signal)
    assert [argv[0] for argv, _kw in calls] == ["scancel", "squeue"]


def test_a_scancel_stopped_by_a_signal_after_it_took_effect_is_confirmed():
    run = _answering(_Proc(-9), _jobs(_entry(state=("CANCELLED",))))
    result = scheduler.Scheduler(run=run, sleep=lambda s: None).cancel(
        scheduler.job_from(_entry()))
    assert (result.outcome, result.detail) == ("confirmed", "canceled 100; now CANCELLED")


@pytest.mark.parametrize("code,said", [
    (137, "exited 137, which a wrapper reports when signal 9 stops the program it runs"),
    (143, "exited 143, which a wrapper reports when signal 15 stops the program it runs"),
    (130, "exited 130, which a wrapper reports when signal 2 stops the program it runs"),
    (124, "exited 124, which timeout(1) reports when its time limit stops the program it runs"),
])
def test_a_scancel_whose_wrapper_reports_it_stopped_may_have_canceled_the_job(code, said):
    calls = []
    run = _answering(_Proc(code), _jobs(_entry()), calls=calls)
    result = scheduler.Scheduler(run=run, sleep=lambda s: None, attempts=1).cancel(
        scheduler.job_from(_entry()))
    assert (result.outcome, result.detail) == (
        "attempted", "scancel 100 %s, so Slurm may have accepted it, but Slurm did not show the "
                     "job canceled (now RUNNING)" % said)
    assert [argv[0] for argv, _kw in calls] == ["scancel", "squeue"]


def test_a_scancel_whose_wrapper_reports_it_stopped_after_it_took_effect_is_confirmed():
    run = _answering(_Proc(137), _jobs(_entry(state=("CANCELLED",))))
    result = scheduler.Scheduler(run=run, sleep=lambda s: None).cancel(
        scheduler.job_from(_entry()))
    assert (result.outcome, result.detail) == ("confirmed", "canceled 100; now CANCELLED")


@pytest.mark.parametrize("code", [1, 2, 75, 127, 255])
def test_a_scancel_that_exits_with_an_error_of_its_own_is_a_failure(code):
    calls = []
    result = scheduler.Scheduler(run=_answering(_Proc(code), calls=calls)).cancel(
        scheduler.job_from(_entry()))
    assert (result.outcome, result.detail) == ("failed", "scancel exited %d" % code)
    assert [argv[0] for argv, _kw in calls] == ["scancel"]


def test_a_scancel_that_did_not_answer_in_time_but_took_effect_is_confirmed():
    run = _answering(subprocess.TimeoutExpired("scancel", 60),
                     _jobs(_entry(state=("CANCELLED",))))
    result = scheduler.Scheduler(run=run, sleep=lambda s: None).cancel(
        scheduler.job_from(_entry()))
    assert (result.outcome, result.detail) == ("confirmed", "canceled 100; now CANCELLED")


def test_any_state_flag_beside_running_is_not_running():
    assert not scheduler.job_from(_entry(state=("RUNNING", "UPDATE_DB"))).running


def test_a_requeued_job_is_not_a_confirmed_cancellation():
    run = _answering(_Proc(0), *[_jobs(_entry(state=("PENDING", "REQUEUED")))] * 3)
    result = scheduler.Scheduler(run=run, sleep=lambda s: None, attempts=3).cancel(
        scheduler.job_from(_entry()))
    assert result.outcome == "attempted" and "PENDING" in result.detail


def test_a_job_shown_cancelled_is_confirmed():
    run = _answering(_Proc(0), _jobs(_entry(state=("CANCELLED", "COMPLETING"))))
    result = scheduler.Scheduler(run=run, sleep=lambda s: None).cancel(
        scheduler.job_from(_entry()))
    assert result.outcome == "confirmed" and "CANCELLED" in result.detail


LATER_START = {"set": True, "infinite": False, "number": 1_790_000_600}


def test_a_requeued_run_shown_cancelled_leaves_the_cancel_of_the_first_run_unknown():
    calls = []
    run = _answering(_Proc(0), _jobs(_entry(state=("CANCELLED",), start_time=LATER_START)),
                     calls=calls)
    result = scheduler.Scheduler(run=run, sleep=lambda s: None, attempts=3).cancel(
        scheduler.job_from(_entry()))
    assert (result.outcome, result.detail) == (
        "attempted", "scancel 100 exited 0, but Slurm shows another run of job 100 now, started "
                     "at 1790000600, not the run started at 1790000000, so whether that run was "
                     "canceled is not known")
    assert [argv[0] for argv, _kw in calls] == ["scancel", "squeue"]


@pytest.mark.parametrize("over,said", [
    ({"start_time": LATER_START, "user_name": "bob", "partition": "cpu"},
     "another run of job 100"),
    ({"array_job_id": {"set": True, "number": 90}, "array_task_id": {"set": True, "number": 3}},
     "gives job id 100 to 90_3, not to 100"),
    ({"het_job_id": {"set": True, "number": 99}},
     "gives job id 100 to 100 in heterogeneous job 99, not to 100"),
], ids=["another-start", "array-element", "heterogeneous-component"])
def test_a_reused_job_id_shown_cancelled_does_not_confirm_the_cancel(over, said):
    run = _answering(subprocess.TimeoutExpired("scancel", 60),
                     _jobs(_entry(state=("CANCELLED",), **over)))
    result = scheduler.Scheduler(run=run, sleep=lambda s: None, timeout=60).cancel(
        scheduler.job_from(_entry()))
    assert result.outcome == "attempted"
    assert result.detail.startswith("scancel 100 did not answer within 60s")
    assert said in result.detail and result.detail.endswith("is not known")


def test_a_run_whose_start_is_not_known_is_never_confirmed_by_a_cancelled_answer():
    job = scheduler.JobNow(jobid="100", states=("RUNNING",), user="alice", account="lab",
                           partition="gpu")
    run = _answering(_Proc(0), _jobs(_entry(state=("CANCELLED",))))
    result = scheduler.Scheduler(run=run, sleep=lambda s: None).cancel(job)
    assert result.outcome == "attempted" and "no known start time" in result.detail


def test_the_same_run_of_an_array_element_shown_cancelled_confirms_its_cancel():
    element = _entry(jobid=125, array_job_id={"set": True, "number": 123},
                     array_task_id={"set": True, "number": 4})
    calls = []
    run = _answering(_Proc(0), _jobs(dict(element, job_state=["CANCELLED"])), calls=calls)
    result = scheduler.Scheduler(run=run, sleep=lambda s: None).cancel(
        scheduler.job_from(element))
    assert (result.outcome, result.detail) == ("confirmed", "canceled 123_4; now CANCELLED")
    assert calls[0][0][-1] == "123_4" and calls[1][0][-1] == "--jobs=125"


def test_an_array_element_is_found_and_canceled_by_its_own_name():
    element = _entry(jobid=125, array_job_id={"set": True, "number": 123},
                     array_task_id={"set": True, "number": 4})
    calls = []
    found = scheduler.Scheduler(run=_answering(_jobs(element), calls=calls)).jobs(["123_4"])
    assert list(found) == ["123_4"] and calls[0][0][-1] == "--jobs=123_4"
    assert scheduler.Scheduler().cancel_argv(found["123_4"])[-1] == "123_4"
