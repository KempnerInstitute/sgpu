"""A squeue or sacct that does not answer sgpu report: it gets the flags report shares with scope."""

import signal

import pytest

from sgpu.report import collect, settings
from sgpu.scope.errors import SlurmTimeout
from tests.stalled_slurm import stubbed, within

DEADLINE = 10


@pytest.fixture
def stubs(tmp_path, monkeypatch):
    found = stubbed(monkeypatch, tmp_path)
    scope = tmp_path / "scope.toml"
    scope.write_text("[defaults]\ntimeout = 1\n")
    found.config = str(scope)
    yield found
    found.stop()


def _measure(stubs, selection):
    ended = within(DEADLINE, lambda: collect.measure(selection, config_path=stubs.config))
    assert ended, "sgpu report still waited %ds later" % DEADLINE
    assert isinstance(ended[0], SlurmTimeout), "%s: %s" % (type(ended[0]).__name__, ended[0])
    return str(ended[0])


def test_report_names_a_stalled_sacct_with_the_flags_that_narrow_finished_jobs(stubs):
    stubs.stall("sacct")
    message = _measure(stubs, settings.Selection(jobids=("7",), data="averaged"))
    assert message.startswith("sacct query timed out after 1s; the selection likely spans too "
                              "many jobs for\nsacct to return in time."), message
    assert "  -N N " in message and "  -S DATE -E DATE " in message, message
    assert message.endswith("--timeout SECONDS (--timeout 0 disables it)."), message
    assert [proc.returncode for proc in stubs.ran("sacct")] == [-signal.SIGKILL]


def test_report_names_a_stalled_squeue_with_its_timeout_flag_alone(stubs):
    stubs.stall("squeue")
    message = _measure(stubs, settings.Selection(mode="running", explicit_mode=True,
                                                 user="alice", data="averaged"))
    assert message.startswith("squeue query timed out after 1s; the Slurm controller did not "
                              "answer squeue in time"), message
    assert message.endswith("--timeout SECONDS (--timeout 0 disables it)."), message
    assert "-N N" not in message and "sacct" not in message, message
    assert [proc.returncode for proc in stubs.ran("squeue")] == [-signal.SIGKILL]
