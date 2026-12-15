"""A squeue or sacct that does not answer sgpu sweep: the hint names [defaults] timeout."""

import signal
import types

import pytest

from sgpu.sweep import sweep
from tests.stalled_slurm import stubbed, within

DEADLINE = 10

CONFIGURED_LIMIT = "raise [defaults] timeout in scope.toml (0 removes the limit)."


@pytest.fixture
def stubs(tmp_path, monkeypatch):
    found = stubbed(monkeypatch, tmp_path)
    yield found
    found.stop()


def _ended(call):
    ended = within(DEADLINE, call)
    assert ended, "sgpu sweep still waited %ds later" % DEADLINE
    return ended[0]


def test_a_stalled_squeue_leaves_identities_blank_and_names_the_configured_limit(stubs, capsys):
    stubs.stall("squeue")
    plan = types.SimpleNamespace(min_elapsed=0, timeout=1)
    assert _ended(lambda: sweep.identities_for("gpu", plan)) == ({}, False)
    err = capsys.readouterr().err
    assert ("sweep: gpu: identity lookup failed (squeue query timed out after 1s; the Slurm "
            "controller may be busy; try again later, or " + CONFIGURED_LIMIT + ")") in err, err
    assert "--timeout" not in err and "-N N" not in err, err
    assert [proc.returncode for proc in stubs.ran("squeue")] == [-signal.SIGKILL]


def test_a_stalled_sacct_leaves_allocations_out_and_names_the_configured_limit(stubs, capsys):
    stubs.stall("sacct")
    plan = types.SimpleNamespace(timeout=1)
    assert _ended(lambda: sweep.allocations_for(["7"], plan)) == {}
    err = capsys.readouterr().err
    assert ("sweep: allocation lookup failed (sacct query timed out after 1s; try again later, "
            "or " + CONFIGURED_LIMIT + ")") in err, err
    assert "--timeout" not in err and "-N N" not in err, err
    assert [proc.returncode for proc in stubs.ran("sacct")] == [-signal.SIGKILL]
