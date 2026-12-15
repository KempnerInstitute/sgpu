"""A squeue or sacct that does not answer: it is named, with only the hints of the calling tool."""

import re
import signal

import pytest

from sgpu.scope import probe, running, slurm
from sgpu.scope.cli import main
from sgpu.scope.errors import NoRunningJob, SlurmFailed, SlurmTimeout
from sgpu.scope.running import RunningSelection
from sgpu.scope.slurm import run_capture
from tests.patching import patched_everywhere
from tests.stalled_slurm import stubbed, within

DEADLINE = 10

FINISHED_JOB_FLAGS = ("-N", "-D", "-S", "-E")

SCOPE_SACCT = ("the selection likely spans too many jobs for\nsacct to return in time. Narrow it "
               "(in increasing order of help):\n  -N N ")

SCOPE_LIMIT = "raise/disable the cap with\n--timeout SECONDS (--timeout 0 disables it)."

CONFIGURED_LIMIT = "raise [defaults] timeout in scope.toml (0 removes the limit)."


@pytest.fixture
def stubs(tmp_path, monkeypatch):
    """Stub Slurm commands behind the real run_capture, which the scope tests otherwise refuse."""
    found = stubbed(monkeypatch, tmp_path)
    monkeypatch.setenv("USER", "someone")
    with patched_everywhere(monkeypatch, (slurm, "run_capture", run_capture)):
        yield found
        found.stop()


def _outcome(call):
    ended = within(DEADLINE, call)
    assert ended, "the call still waited %ds later" % DEADLINE
    return ended[0]


def _scope_error(argv, capsys):
    ended = _outcome(lambda: main(argv))
    assert isinstance(ended, SystemExit) and ended.code == 1, ended
    err = capsys.readouterr().err
    assert err.startswith("sgpu scope: error: "), err
    return err[len("sgpu scope: error: "):].rstrip("\n")


def _flags_in(message):
    return [flag for flag in FINISHED_JOB_FLAGS if re.search(r"(?<![\w-])%s\b" % flag, message)]


def test_stop_reaps_the_stub_and_waits_for_a_call_that_outlived_its_deadline(stubs):
    stubs.stall("squeue")
    ended = within(0.5, lambda: run_capture(["squeue", "-h"], None, "squeue query"))
    assert ended == [], "the call ended before its stub was killed"
    stubs.stop()
    assert [proc.returncode for proc in stubs.ran("squeue")] == [-signal.SIGKILL]
    assert len(ended) == 1 and isinstance(ended[0], SlurmFailed), ended


def test_outside_any_tool_a_timeout_is_stated_without_a_hint(stubs):
    stubs.stall("squeue")
    raised = _outcome(lambda: run_capture(["squeue", "-h"], 1, "squeue query"))
    assert isinstance(raised, SlurmTimeout), raised
    assert str(raised) == "squeue query timed out after 1s."
    assert [proc.returncode for proc in stubs.ran("squeue")] == [-signal.SIGKILL]


def test_scope_names_a_stalled_squeue_with_its_timeout_flag_alone(stubs, capsys):
    stubs.stall("squeue")
    message = _scope_error(["running", "--timeout", "1"], capsys)
    assert message.startswith("squeue query timed out after 1s; the Slurm controller did not "
                              "answer squeue in time"), message
    assert message.endswith(SCOPE_LIMIT), message
    assert _flags_in(message) == [] and "sacct" not in message, message
    assert [proc.returncode for proc in stubs.ran("squeue")] == [-signal.SIGKILL]


def test_scope_names_a_stalled_sacct_with_the_flags_that_narrow_finished_jobs(stubs, capsys):
    stubs.stall("sacct")
    message = _scope_error(["-N", "5", "--timeout", "1"], capsys)
    assert message.startswith("sacct query timed out after 1s; " + SCOPE_SACCT), message
    assert _flags_in(message) == list(FINISHED_JOB_FLAGS), message
    assert "--timeout SECONDS (--timeout 0 disables it)." in message, message
    assert [proc.returncode for proc in stubs.ran("sacct")] == [-signal.SIGKILL]


def test_scope_gives_a_squeue_that_cannot_start_no_finished_job_flags(stubs, capsys):
    stubs.unstartable("squeue")
    message = _scope_error(["running", "-j", "7", "--timeout", "1"], capsys)
    assert message.startswith("squeue query could not be started ("), message
    assert message.endswith(")."), message
    assert _flags_in(message) == [], message


def test_scope_gives_an_sacct_that_cannot_start_the_flags_that_narrow_it(stubs, capsys):
    stubs.unstartable("sacct")
    message = _scope_error(["-j", "7", "--timeout", "1"], capsys)
    assert message.startswith("sacct query could not be started ("), message
    assert message.endswith("; if the argument list is too long,\nnarrow the selection with "
                            "-N, -D, or -S/-E."), message


def test_scope_probe_names_its_configured_limit_for_a_stalled_sacct(stubs):
    stubs.stall("sacct")
    raised = _outcome(lambda: probe.probe_series(None, "7", 1))
    assert isinstance(raised, SlurmTimeout), "%s: %s" % (type(raised).__name__, raised)
    assert str(raised) == "sacct query timed out after 1s; try again later, or " + CONFIGURED_LIMIT


def test_named_jobs_are_not_read_as_finished_when_squeue_does_not_answer(stubs):
    stubs.stall("squeue")
    raised = _outcome(lambda: running.fetch_jobs(RunningSelection(jobids=["7"]), 1))
    assert isinstance(raised, SlurmTimeout), "%s: %s" % (type(raised).__name__, raised)
    assert str(raised).startswith("squeue query timed out after 1s"), raised
    assert [proc.returncode for proc in stubs.ran("squeue")] == [-signal.SIGKILL]


def test_a_named_job_that_squeue_no_longer_knows_is_not_running(stubs):
    stubs.refuse("squeue", "slurm_load_jobs error: Invalid job id specified")
    raised = _outcome(lambda: running.fetch_jobs(RunningSelection(jobids=["7"]), 1))
    assert isinstance(raised, NoRunningJob), "%s: %s" % (type(raised).__name__, raised)
    assert "no running job matches 7" in str(raised)
