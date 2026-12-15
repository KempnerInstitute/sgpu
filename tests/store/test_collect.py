import base64
import dataclasses
import gzip
import json
import time

import pytest

from sgpu.scope import store
from sgpu.scope.errors import ScopeError
from sgpu.store import collect as sc
from tests.digits import spelled
from tests.fake_sacct import answer, delimiter_of, gpu_row

STEP = 60
START = 993_600


def test_a_glob_is_expanded_against_the_partitions_that_exist():
    known = ["kempner", "kempner_h100", "kempner_interactive", "gpu_test", "shared"]
    assert sc.resolve_partitions(["kempner_*"], known) == ["kempner_h100",
                                                           "kempner_interactive"]


def test_a_literal_name_needs_no_glob_and_an_unknown_one_is_dropped():
    known = ["kempner", "gpu_test"]
    assert sc.resolve_partitions(["kempner", "retired"], known) == ["kempner"]


def test_overlapping_patterns_name_a_partition_once():
    known = ["kempner_h100", "kempner_h200"]
    assert sc.resolve_partitions(["kempner_*", "kempner_h100"], known) == [
        "kempner_h100", "kempner_h200"]


def test_a_month_bounds_the_windows_to_that_month():
    began, ended = sc.month_range("2026-08")
    assert time.strftime("%Y-%m-%d", time.gmtime(began)) == "2026-08-01"
    assert time.strftime("%Y-%m-%d", time.gmtime(ended)) == "2026-08-31"


@pytest.mark.parametrize("month", spelled("2026-08"), ids=ascii)
def test_a_month_in_digits_other_than_ascii_is_refused(month):
    with pytest.raises(ScopeError, match="YYYY-MM"):
        sc.month_range(month)


def test_a_december_month_rolls_into_the_next_year():
    began, ended = sc.month_range("2026-12")
    assert time.strftime("%Y-%m-%d", time.gmtime(ended)) == "2026-12-31"


def test_the_end_is_the_last_instant_of_the_month_not_the_first_of_the_next():
    began, ended = sc.month_range("2026-08")
    nxt, _ = sc.month_range("2026-09")
    assert ended == nxt - 1


def test_a_month_that_is_not_a_month_is_refused():
    for bad in ("2026", "2026-13", "26-08", "August", "2026-00", ""):
        with pytest.raises(ScopeError):
            sc.month_range(bad)


def test_the_sacct_call_filters_states_in_the_query_not_afterwards(monkeypatch):
    seen = {}

    def capture(cmd, timeout, what, **kw):
        seen["cmd"] = cmd
        return ""

    monkeypatch.setattr(sc.slurm, "run_capture", capture)
    sc.user_runs(None, 1_000_000, 1_007_200, ("kempner",), None, all_users=True)
    cmd = seen["cmd"]
    assert "-s" in cmd, "sacct was asked for every state, which does not return on old windows"
    states = cmd[cmd.index("-s") + 1].split(",")
    assert states, "the -s flag was passed with nothing after it"
    assert set(states) == {s.upper() for s in sc.slurm.FINISHED_STATES} | {"REQUEUED"}


def _sacct_row(state, start, end, nodelist):
    fields = dict.fromkeys(sc.slurm.FETCH_FIELDS.split(","), "")
    fields.update(JobID="46903949_21", State=state, JobName="j", Elapsed="01:00:00",
                  NNodes="1", AllocTRES="gres/gpu=1", Start=start, End=end,
                  JobIDRaw="46925568", Cluster="odyssey", User="alice", NodeList=nodelist)
    return sc.slurm.FETCH_DELIMITER.join(fields.values())


def test_a_requeued_placement_is_archived_as_its_own_run(monkeypatch):
    rows = [_sacct_row("REQUEUED", "2026-09-17T19:02:11", "2026-09-17T19:03:22", "n1"),
            _sacct_row("COMPLETED", "2026-09-17T19:58:20", "2026-09-17T21:18:46", "n2")]
    monkeypatch.setattr(sc.slurm, "run_capture", lambda *a, **k: "\n".join(rows))
    runs = sc.user_runs(None, 0, 2_000_000_000, (), None, all_users=True)
    assert [(r.state, r.nodelist) for r in runs] == [("REQUEUED", "n1"), ("COMPLETED", "n2")]
    assert len({r.start for r in runs}) == 2, "the two runs would share a key"


@pytest.mark.parametrize("state", ["RUNNING", "PENDING"])
def test_a_live_row_is_still_not_archived(monkeypatch, state):
    monkeypatch.setattr(sc.slurm, "run_capture", lambda *a, **k: _sacct_row(
        state, "2026-09-17T19:58:20", "Unknown", "n2"))
    assert sc.user_runs(None, 0, 2_000_000_000, (), None, all_users=True) == []


AUGUST_SECOND = (sc.slurm.epoch("2026-08-01T12:00:00"), sc.slurm.epoch("2026-08-02T12:00:00"))


@pytest.mark.parametrize("name", ["train|fold", "a|b|c"])
def test_a_pipe_in_a_job_name_keeps_the_run_and_its_allocation_in_the_archive(
        monkeypatch, capsys, name):
    monkeypatch.setattr(sc.slurm, "run_capture",
                        lambda cmd, *a, **k: answer(cmd, [gpu_row("100", JobName=name)]))
    runs, failures = sc.runs_ending_in(*AUGUST_SECOND, (), None, report_failures=True)
    assert [(r.jobid_raw, r.name, r.gpus, r.cpus, r.user) for r in runs] == [
        ("100", name, 4, 8, "alice")], "the run was dropped or read with its fields moved"
    assert (runs[0].start, runs[0].end) == (sc.slurm.epoch("2026-08-02T00:00:00"),
                                            sc.slurm.epoch("2026-08-02T01:00:00"))
    assert sc.job_of(runs[0]).gpus_alloc == 4
    assert failures == 0
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("nodes", ["-1", "1_0", "1.5", "inf"])
def test_a_node_count_that_is_no_whole_number_is_archived_as_unknown(monkeypatch, nodes):
    monkeypatch.setattr(sc.slurm, "run_capture",
                        lambda cmd, *a, **k: answer(cmd, [gpu_row("100")]))
    runs, _failures = sc.runs_ending_in(*AUGUST_SECOND, (), None, report_failures=True)
    assert sc.job_of(runs[0]).nodes == 1
    assert sc.job_of(dataclasses.replace(runs[0], nodes=nodes)).nodes == 0


def test_an_unreadable_sacct_record_fails_its_slice_and_is_named(monkeypatch, capsys):
    def fake(cmd, *a, **k):
        cut = delimiter_of(cmd)
        return answer(cmd, [gpu_row("100"), gpu_row("101", JobName="a%sb" % cut)])

    monkeypatch.setattr(sc.slurm, "run_capture", fake)
    runs, failures = sc.runs_ending_in(*AUGUST_SECOND, (), None, report_failures=True)
    assert [r.jobid_raw for r in runs] == ["100"]
    assert failures == 1, "a slice with a record that could not be read counted as whole"
    err = capsys.readouterr().err
    assert "1 sacct record(s) could not be read and are left out" in err, err
    assert "the sacct record of job 101 has %d fields" % (sc.slurm.FETCH_FIELD_COUNT + 1) in err


def test_a_malformed_summary_keeps_its_run_without_it_and_fails_no_slice(monkeypatch, capsys):
    stats = {"total_time": 3600, "nodes": {"node01": {"cpus": 8, "total_time": 7200}}}
    comments = {"100": stats, "101": {"nodes": {"node01": {"gpu_utilization": [90]}}}}

    def fake(cmd, *a, **k):
        return answer(cmd, [gpu_row(jid, AdminComment="JS1:" + base64.b64encode(
            gzip.compress(json.dumps(comment).encode())).decode())
            for jid, comment in comments.items()])

    monkeypatch.setattr(sc.slurm, "run_capture", fake)
    runs, failures = sc.runs_ending_in(*AUGUST_SECOND, (), None, report_failures=True)
    assert [(r.jobid_raw, r.stats) for r in runs] == [("100", stats), ("101", {})]
    assert failures == 0
    assert capsys.readouterr().err == ("note: job 101: its jobstats summary is left out, "
                                       "because a node's gpu_utilization is not an object\n")


def test_a_repair_names_an_unreadable_record_to_its_caller(monkeypatch):
    monkeypatch.setattr(sc.slurm, "run_capture", lambda cmd, *a, **k: answer(
        cmd, [gpu_row("100"), gpu_row("101", Start="soon")]))
    unreadable: list[str] = []
    runs = sc.runs_of_jobs(["100", "101"], None, unreadable=unreadable)
    assert [r.jobid_raw for r in runs] == ["100"]
    assert unreadable == ["the sacct record of job 101: Start is not a time"]


def test_a_requeued_run_is_not_an_unfinished_one_in_the_archive():
    assert "REQUEUED" not in store.UNFINISHED


def test_no_live_state_is_ever_asked_for():
    live = {s.upper() for s in sc.slurm.LIVE_STATES}
    assert not (live & {s.upper() for s in sc.slurm.FINISHED_STATES})


def test_a_range_is_sliced_into_weeks():
    got = sc.sacct_slices(0, 30 * 86400)
    assert len(got) == 5, "a 30-day range is four whole weeks and a remainder"
    assert all(end - began <= sc.SACCT_SLICE_SECONDS for began, end in got)


def test_the_slices_tile_the_range_with_no_gap_and_no_overlap():
    began, ended = 1_000_000, 1_000_000 + 20 * 86400
    got = sc.sacct_slices(began, ended)
    assert got[0][0] == began and got[-1][1] == ended
    for (_, prior_end), (next_began, _) in zip(got, got[1:]):
        assert next_began == prior_end + 1, "slices do not abut"


def test_a_range_shorter_than_a_slice_is_one_slice():
    assert sc.sacct_slices(0, 3600) == [(0, 3600)]


def test_an_empty_range_is_no_slices():
    assert sc.sacct_slices(500, 400) == []


def test_the_slice_width_is_inside_the_measured_cliff():
    assert sc.SACCT_SLICE_SECONDS <= 14 * 86400
    assert sc.SACCT_SLICE_SECONDS >= 86400, "a slice per day would be 180 queries per backfill"


class _Run:
    def __init__(self, raw, start, end, gpus=1, elapsed=None):
        self.jobid, self.jobid_raw = str(raw), raw
        self.start, self.end = start, end
        self.duration = elapsed if elapsed is not None else (end - start)
        self.gpus, self.unfinished = gpus, False


def test_only_runs_that_ended_inside_the_range_are_returned(monkeypatch):
    began, ended = 1_000_000, 1_100_000
    monkeypatch.setattr(sc, "user_runs", lambda *a, **k: [
        _Run(1, began - 500, began + 10),
        _Run(2, began + 10, ended + 500),
        _Run(3, began + 20, ended - 20),
    ])
    got = sc.runs_ending_in(began, ended, ("kempner",), None)
    assert sorted(r.jobid_raw for r in got) == [1, 3]


def test_a_run_seen_in_two_slices_is_returned_once(monkeypatch):
    began, ended = 0, 20 * 86400
    monkeypatch.setattr(sc, "user_runs",
                        lambda user, s, e, *a, **k: [_Run(7, 100, 200)])
    got = sc.runs_ending_in(began, ended, ("kempner",), None)
    assert len(got) == 1


def test_two_runs_of_one_job_both_survive_deduplication(monkeypatch):
    monkeypatch.setattr(sc, "user_runs", lambda *a, **k: [
        _Run(9, 100, 200), _Run(9, 5000, 5100)])
    got = sc.runs_ending_in(0, 10_000, ("kempner",), None)
    assert len(got) == 2


def test_the_work_list_is_ordered_by_when_each_run_ended(monkeypatch):
    monkeypatch.setattr(sc, "user_runs", lambda *a, **k: [
        _Run(3, 0, 900), _Run(1, 0, 100), _Run(2, 0, 500)])
    got = sc.runs_ending_in(0, 10_000, ("kempner",), None)
    assert [r.jobid_raw for r in got] == [1, 2, 3]


def test_one_slices_failure_does_not_lose_the_others(monkeypatch):
    calls = {"n": 0}

    def flaky(user, s, e, *a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise ScopeError("sacct timed out")
        return [_Run(calls["n"], s, s + 10)]

    monkeypatch.setattr(sc, "user_runs", flaky)
    got, failed = sc.runs_ending_in(0, 20 * 86400, ("kempner",), None,
                                    report_failures=True)
    assert failed == 1
    assert len(got) == 2


def test_a_month_is_cut_into_slices_no_wider_than_sacct_can_answer():
    got = sc.month_slices("2026-03")
    assert len(got) == 5
    assert all(end - began <= sc.SACCT_SLICE_SECONDS for began, end in got)


def test_the_slices_of_a_month_tile_it_exactly():
    began, ended = sc.month_range("2026-03")
    got = sc.month_slices("2026-03")
    assert got[0][0] == began and got[-1][1] == ended
    for (_, prior), (nxt, _) in zip(got, got[1:]):
        assert nxt == prior + 1


def test_no_slice_crosses_into_the_next_month():
    for month in ("2026-02", "2026-03", "2026-12"):
        began, ended = sc.month_range(month)
        for slice_began, slice_ended in sc.month_slices(month):
            assert began <= slice_began <= slice_ended <= ended


def test_february_has_fewer_slices_than_a_long_month():
    assert len(sc.month_slices("2026-02")) <= len(sc.month_slices("2026-01"))


def test_a_slice_is_addressable_by_number():
    every = sc.month_slices("2026-03")
    assert sc.month_slices("2026-03")[2] == every[2]
    assert sc.slice_of("2026-03", 3) == every[2], "--slice is 1-based"


def test_a_slice_number_past_the_end_is_nothing_rather_than_an_error():
    assert sc.slice_of("2026-02", 99) is None


def test_a_slice_number_below_one_is_refused():
    for bad in (0, -1):
        with pytest.raises(ScopeError):
            sc.slice_of("2026-03", bad)


