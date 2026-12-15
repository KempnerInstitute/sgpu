"""A squeue or sacct that never answers: the view stops it at its limit and says so."""

import signal
import time

import pytest

from sgpu.scope.errors import NoRunningJob
from sgpu.view import collect, show
from sgpu.view import tree as jtree
from tests.stalled_slurm import stubbed, within

LIMIT = 1

DEADLINE = 10

MORE_TIME = "allow more time with [select] timeout in view.toml."

SQUEUE_STOPPED = ("squeue query timed out after 1s; the Slurm controller may be busy; try again, "
                  "or " + MORE_TIME)

SACCT_STOPPED = "sacct query timed out after 1s; narrow the selection, or " + MORE_TIME

UNKNOWN_JOB = "slurm_load_jobs error: Invalid job id specified"


@pytest.fixture
def stubs(tmp_path, monkeypatch):
    """Stub Slurm commands, and a scope.toml whose [defaults] timeout is LIMIT seconds."""
    found = stubbed(monkeypatch, tmp_path)
    scope = tmp_path / "scope.toml"
    scope.write_text("[defaults]\ntimeout = %d\n" % LIMIT)
    monkeypatch.setenv("SGPU_SCOPE_CONFIG", str(scope))
    monkeypatch.setenv("USER", "someone")
    yield found
    found.stop()


def test_a_stalled_squeue_ends_the_first_fetch_at_scopes_limit(stubs, capsys):
    stubs.stall("squeue")
    ended = within(DEADLINE, lambda: show.main(["--outline"]))
    reaped = [proc.returncode for proc in stubs.ran("squeue")]
    stubs.stop()
    assert ended == [1], "sgpu view still waited on squeue %ds later" % DEADLINE
    assert reaped == [-signal.SIGKILL], "the stalled squeue was not killed and reaped"
    err = capsys.readouterr().err
    assert "sgpu view: fetch failed: SlurmTimeout: " + SQUEUE_STOPPED in err, err


def test_a_squeue_that_cannot_start_is_given_no_finished_job_flags(stubs, capsys):
    stubs.unstartable("squeue")
    ended = within(DEADLINE, lambda: show.main(["--outline"]))
    assert ended == [1], ended
    err = capsys.readouterr().err.splitlines()[-1]
    assert err.startswith("sgpu view: fetch failed: ScopeError: squeue query could not be "
                          "started ("), err
    assert err.endswith(")."), err


def test_a_stalled_squeue_for_named_jobs_is_an_error_not_a_sign_they_finished(stubs, capsys):
    stubs.stall("squeue")
    stubs.answer_nothing("sacct")
    ended = within(DEADLINE, lambda: show.main(["-j", "7", "--outline"]))
    reaped = [proc.returncode for proc in stubs.ran("squeue")]
    stubs.stop()
    assert ended == [1], "sgpu view returned %r, not the status of a failed fetch" % ended
    assert reaped == [-signal.SIGKILL], "the stalled squeue was not killed and reaped"
    assert stubs.ran("sacct") == [], "the view fell back to sacct after squeue did not answer"
    err = capsys.readouterr().err
    assert "reading the historical view instead" not in err, err
    assert "sgpu view: fetch failed: SlurmTimeout: " + SQUEUE_STOPPED in err, err


def test_a_stalled_sacct_ends_the_fallback_to_finished_jobs(stubs, capsys):
    stubs.refuse("squeue", UNKNOWN_JOB)
    stubs.stall("sacct")
    ended = within(DEADLINE, lambda: show.main(["-j", "7", "--outline"]))
    reaped = [proc.returncode for proc in stubs.ran("sacct")]
    stubs.stop()
    assert ended == [1], "sgpu view still waited on sacct %ds later" % DEADLINE
    assert reaped == [-signal.SIGKILL], "the stalled sacct was not killed and reaped"
    err = capsys.readouterr().err
    assert "sgpu view: 7 not running; reading the historical view instead" in err, err
    assert "sgpu view: fetch failed: SlurmTimeout: " + SACCT_STOPPED in err, err


@pytest.mark.asyncio
async def test_a_stalled_refresh_keeps_the_tree_and_says_why(stubs, sample):
    pytest.importorskip("textual", reason="needs textual")
    from textual.widgets import Static
    from textual.widgets import Tree as TreeWidget

    from sgpu.view.app import ViewApp

    stubs.stall("squeue")
    columns, rows = sample
    selection = collect.Selection(user="someone")
    app = ViewApp(jtree.build(columns, rows), refetch=lambda: collect.fetch(selection),
                  fetch=collect.Fetch(columns=tuple(columns), rows=tuple(rows),
                                      fetched_at=1755612100, selection="fixture"))
    notes = []
    async with app.run_test() as pilot:
        app.notify = lambda message, **kwargs: notes.append(message)
        await pilot.press("r")
        give_up = time.monotonic() + DEADLINE
        while not notes and time.monotonic() < give_up:
            await pilot.pause(0.05)
        reaped = [proc.returncode for proc in stubs.ran("squeue")]
        stubs.stop()
        assert notes, "the refresh still waited on squeue %ds later" % DEADLINE
        status = str(app.query_one("#status", Static).content)
        users = [str(node.label) for node in app.query_one("#tree", TreeWidget).root.children]
    assert reaped == [-signal.SIGKILL], "the stalled squeue was not killed and reaped"
    assert notes == ["refresh failed: SlurmTimeout: " + SQUEUE_STOPPED], notes
    assert "fixture" in status and users == ["alice", "bala"], (status, users)


@pytest.mark.parametrize("chosen, configured, limit", [
    (None, 7, 7), (None, 0, 60), (2.5, 7, 2.5),
], ids=["scopes-default", "sixty-when-neither-sets-one", "the-views-own"])
def test_the_first_call_and_the_fallback_share_one_finite_limit(tmp_path, monkeypatch, chosen,
                                                                configured, limit):
    config = tmp_path / "scope.toml"
    config.write_text("[defaults]\ntimeout = %s\n" % configured)
    seen = []

    def emit_timeseries(request, cfg, timeout, workers, specs, step, options, out=None,
                        failed=None):
        seen.append(timeout)
        if request.running:
            raise NoRunningJob("no running job matches 7")

    monkeypatch.setattr("sgpu.scope.select.emit_timeseries", emit_timeseries)
    collect.fetch(collect.Selection(jobids=("7",), timeout=chosen), str(config))
    assert seen == [limit, limit]
