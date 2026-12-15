"""A sacct that does not answer sgpu store: the hint names store's own options."""

import signal

import pytest

from sgpu.scope import config
from sgpu.scope.errors import ScopeError, SlurmTimeout
from sgpu.store import collect, verify
from tests.stalled_slurm import stubbed, within

DEADLINE = 10

SCOPE_ONLY = ("-N N", "-D N", "-S DATE", "-N, -D", "--timeout SECONDS", "--timeout 0")


@pytest.fixture
def stubs(tmp_path, monkeypatch):
    found = stubbed(monkeypatch, tmp_path)
    yield found
    found.stop()


def _raised(call):
    ended = within(DEADLINE, call)
    assert ended, "sgpu store still waited %ds later" % DEADLINE
    return ended[0]


@pytest.mark.parametrize("call", [
    lambda: collect.user_runs("alice", 1787000000, 1787003600, ["gpu"], 1),
    lambda: collect.runs_of_jobs(["7"], 1),
], ids=["a-window", "named-jobs"])
def test_collect_names_its_sacct_timeout_option_for_a_stalled_sacct(stubs, call):
    stubs.stall("sacct")
    raised = _raised(call)
    assert isinstance(raised, SlurmTimeout), "%s: %s" % (type(raised).__name__, raised)
    assert str(raised) == ("sacct timed out after 1s; raise the cap with --sacct-timeout "
                           "SECONDS (--sacct-timeout 0 disables it).")
    assert [proc.returncode for proc in stubs.ran("sacct")] == [-signal.SIGKILL]


def test_collect_gives_an_sacct_that_cannot_start_none_of_scopes_flags(stubs):
    stubs.unstartable("sacct")
    raised = _raised(lambda: collect.user_runs("alice", 1787000000, 1787003600, ["gpu"], 1))
    assert isinstance(raised, ScopeError), "%s: %s" % (type(raised).__name__, raised)
    message = str(raised)
    assert message.startswith("sacct could not be started (") and message.endswith(")."), message
    assert not [flag for flag in SCOPE_ONLY if flag in message], message


def test_verify_names_the_configured_limit_for_a_stalled_sacct(stubs, tmp_path):
    stubs.stall("sacct")
    empty = tmp_path / "scope.toml"
    empty.write_text("")
    cfg = config.load_config(str(empty))
    raised = _raised(lambda: verify.run(["7"], cfg, 1, None, None, 60))
    assert isinstance(raised, SlurmTimeout), "%s: %s" % (type(raised).__name__, raised)
    assert str(raised) == ("sacct query timed out after 1s; try again later, or raise [defaults] "
                           "timeout in scope.toml (0 removes the limit).")
