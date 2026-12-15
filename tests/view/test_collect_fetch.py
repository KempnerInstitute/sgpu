import time

import pytest

from sgpu.scope.errors import ScopeError
from sgpu.view import collect


class _Scope:
    def __init__(self):
        self.csv = ""
        self.failed = {}
        self.requests = []


@pytest.fixture
def scope(monkeypatch):
    """scope's series query, answering with the CSV the test sets."""
    state = _Scope()

    def emit_timeseries(request, cfg, timeout, workers, specs, step, options, out=None,
                        failed=None):
        state.requests.append(request)
        out.write(state.csv)
        failed.update(state.failed)
        return {}

    monkeypatch.setattr("sgpu.scope.select.emit_timeseries", emit_timeseries)
    return state


def test_a_selection_by_partition_and_account_is_summarized_without_a_user():
    selection = collect.Selection(partition="kempner_h100", account="kempner_lab")
    assert selection.summary == "partition kempner_h100 account kempner_lab running"


def test_an_empty_answer_is_an_empty_fetch_named_after_the_selection(scope):
    before = int(time.time())
    got = collect.fetch(collect.Selection(mode="finished", user="alice", days=2))
    assert got.is_empty
    assert (got.columns, got.rows) == ((), ())
    assert got.selection == "user alice finished last 2 days"
    assert before <= got.fetched_at <= int(time.time())


def test_the_queries_that_failed_reach_the_fetch_by_job(scope):
    scope.csv = "JOBID,USER,EPOCH,TIME,NODE,GPU,GPU%,SM_ACT%\n7,alice,1000,,n1,0,0.0,\n"
    scope.failed = {"7": {"SM_ACT%": "the SM_ACT% range query failed: query timed out"}}
    got = collect.fetch(collect.Selection(mode="finished", user="alice", days=2))
    assert got.failed == scope.failed


def test_an_invalid_elapsed_floor_in_scopes_config_is_named_before_any_query(tmp_path, scope):
    config = tmp_path / "scope.toml"
    config.write_text('[defaults]\nrunning_min_elapsed = "soon"\n')
    with pytest.raises(ScopeError) as caught:
        collect.fetch(collect.Selection(mode="running", user="alice"), str(config))
    assert "[defaults] running_min_elapsed in sgpu scope's config is invalid" in str(
        caught.value)
    assert scope.requests == []


def test_blank_lines_in_a_capture_are_ignored():
    columns, rows = collect.parse("\nJOBID,GPU%\n\n7,50\n\n8,60\n")
    assert columns == ["JOBID", "GPU%"]
    assert rows == [{"JOBID": "7", "GPU%": "50"}, {"JOBID": "8", "GPU%": "60"}]


def test_a_short_row_is_padded_with_empty_cells():
    _columns, rows = collect.parse("JOBID,GPU%,SM_ACT%\n7,50\n")
    assert rows == [{"JOBID": "7", "GPU%": "50", "SM_ACT%": ""}]
