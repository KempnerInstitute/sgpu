import subprocess

import pytest

from sgpu.view import collect


class _Squeue:
    def __init__(self):
        self.stdout = ""
        self.returncode = 0
        self.fails = None
        self.calls = []


@pytest.fixture
def squeue(monkeypatch):
    """squeue, answering with what the test sets."""
    state = _Squeue()

    def run(cmd, timeout=None, **_options):
        state.calls.append((cmd, timeout))
        if state.fails is not None:
            raise state.fails
        return subprocess.CompletedProcess(cmd, state.returncode, stdout=state.stdout,
                                           stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    return state


def _flags(cmd):
    return {cmd[i]: cmd[i + 1] for i in range(len(cmd) - 1) if cmd[i].startswith("-")}


def test_the_query_is_narrowed_to_the_selections_user_partition_and_account(squeue):
    collect.slurm_facts_by_job(collect.Selection(user="alice", partition="kempner_h100",
                                                 account="kempner_lab", timeout=5))
    cmd, timeout = squeue.calls[0]
    flags = _flags(cmd)
    assert (flags["-u"], flags["-p"], flags["-A"]) == ("alice", "kempner_h100", "kempner_lab")
    assert "-j" not in flags
    assert timeout == 5


def test_named_jobs_are_asked_for_by_id_alone(squeue):
    collect.slurm_facts_by_job(collect.Selection(jobids=("7", "8"), user="alice"))
    cmd, timeout = squeue.calls[0]
    assert _flags(cmd)["-j"] == "7,8"
    assert "-u" not in cmd
    assert timeout == 30


def test_an_unfiltered_query_asks_only_for_running_jobs(squeue):
    collect.slurm_facts_by_job(collect.Selection(all_users=True))
    cmd, _timeout = squeue.calls[0]
    assert "--states=RUNNING" in cmd
    assert not {"-u", "-p", "-A", "-j"} & set(cmd)


def test_squeue_that_cannot_run_gives_no_facts(squeue):
    squeue.fails = FileNotFoundError("squeue")
    assert collect.slurm_facts_by_job(collect.Selection(user="alice")) == {}


def test_squeue_that_fails_gives_no_facts(squeue):
    squeue.returncode = 1
    squeue.stdout = "7|1:00|kempner\n"
    assert collect.slurm_facts_by_job(collect.Selection(user="alice")) == {}


def test_lines_that_are_not_a_job_are_skipped(squeue):
    squeue.stdout = "7|1:00|kempner\nbroken line\n|2:00|gpu\n 8 | 3:00 | gpu_test \n"
    assert collect.slurm_facts_by_job(collect.Selection(user="alice")) == {
        "7": {"elapsed": "1:00", "partition": "kempner"},
        "8": {"elapsed": "3:00", "partition": "gpu_test"}}
