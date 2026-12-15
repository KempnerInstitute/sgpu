import errno
import os
import time

import pytest

from sgpu.scope import limits, slurm
from sgpu.scope.errors import ScopeError
from sgpu.scope.slurm import (
    TIMESTAMP_FORMAT,
    Selection,
    days_to_window,
    default_user,
    end_of_day,
    epoch,
    fetch,
    query_jobid,
    run_capture,
    select_jobs,
)
from tests.digits import spelled, year_spelled
from tests.fake_sacct import answer, delimiter_of, gpu_row

from .conftest import CPU_STATS, GPU_STATS, make_jobstats


def test_default_user_from_env(monkeypatch):
    monkeypatch.setenv("USER", "carol")
    assert default_user() == "carol"


def test_days_to_window_orders():
    start, end = days_to_window(3)
    assert start < end


def test_end_of_day_from_date():
    assert end_of_day("2026-07-15") == "2026-07-16T00:00:00"


def test_end_of_day_from_datetime_closes_that_calendar_day():
    assert end_of_day("2026-07-15T14:30:00") == "2026-07-16T00:00:00"


def test_end_of_day_unparseable_returns_none():
    assert end_of_day("now-2days") is None


@pytest.mark.parametrize("start", year_spelled("2026-07-15T14:30:00") + year_spelled("2026-07-15"),
                         ids=ascii)
def test_a_time_in_digits_other_than_ascii_has_no_end_of_day_and_is_shown_as_given(start):
    assert end_of_day(start) is None
    assert slurm.format_window(start, start) == "%s .. %s" % (start, start)


def test_epoch():
    assert epoch("Unknown") is None
    assert epoch("") is None
    assert epoch("garbage") is None
    assert isinstance(epoch("2020-01-01T00:00:00"), int)


def test_query_jobid_debrackets_arrays():
    assert query_jobid("18114115_[0-719%64]") == "18114115"
    assert query_jobid("18114115_3") == "18114115_3"
    assert query_jobid("12345") == "12345"


def test_run_capture_success():
    assert run_capture(["echo", "hi"], None, "echo") == "hi\n"


def test_run_capture_nonzero_raises():
    with pytest.raises(ScopeError):
        run_capture(["false"], None, "false")


def test_run_capture_soft_returns_none():
    assert run_capture(["false"], None, "false", soft=True) is None


def test_run_capture_missing_command():
    with pytest.raises(ScopeError):
        run_capture(["jobscope_no_such_command_xyz"], None, "missing")


def test_run_capture_zero_timeout_means_no_limit():
    assert run_capture(["sleep", "0.3"], 0, "sleep") == ""


def test_run_capture_timeout():
    with pytest.raises(ScopeError) as exc:
        run_capture(["sleep", "3"], 0.2, "sleep")
    assert "timed out" in str(exc.value)


def test_slurm_gets_the_standard_time_format_whatever_the_caller_set(monkeypatch):
    monkeypatch.setenv("SLURM_TIME_FORMAT", "relative")
    seen = []

    class Sacct:
        returncode = 0

        def __init__(self, cmd, **kwargs):
            seen.append(kwargs.get("env"))

        def communicate(self, timeout=None):
            return "", ""

    monkeypatch.setattr(slurm.subprocess, "Popen", Sacct)
    run_capture(["sacct", "-j", "1"], None, "sacct query")
    assert seen[0] is not None and seen[0]["SLURM_TIME_FORMAT"] == "standard"
    assert {k: v for k, v in seen[0].items() if k != "SLURM_TIME_FORMAT"} == {
        k: v for k, v in os.environ.items() if k != "SLURM_TIME_FORMAT"}
    assert os.environ["SLURM_TIME_FORMAT"] == "relative"


def test_a_child_reads_the_standard_time_format_and_the_caller_keeps_its_own(monkeypatch):
    monkeypatch.setenv("SLURM_TIME_FORMAT", "%m/%d %H:%M")
    printed = run_capture(["sh", "-c", 'printf %s "$SLURM_TIME_FORMAT"'], None, "sh")
    assert printed == "standard"
    assert os.environ["SLURM_TIME_FORMAT"] == "%m/%d %H:%M"


def test_select_jobs_explicit_ids_bypass():
    ids, desc = select_jobs(Selection(user="alice", jobids=["5", "6"]), None)
    assert ids == ["5", "6"]
    assert desc == "2 job ID(s)"


def test_select_jobs_skips_jobs_that_have_not_finished(monkeypatch):
    monkeypatch.setattr(slurm, "run_capture",
                        lambda *a, **k: "100|COMPLETED\n101|RUNNING\n"
                                        "102|PENDING\n103|SUSPENDED\n")
    ids, desc = select_jobs(Selection(user="alice"), None)
    assert ids == ["100"]
    assert desc == "now-30days .. now, completed"


def _rows(n, first=100):
    return "".join("%d|COMPLETED\n" % (first + i) for i in range(n))


def test_an_ordinary_selection_draws_no_breadth_note(monkeypatch, capsys):
    monkeypatch.setattr(slurm, "run_capture", lambda *a, **k: _rows(200))
    ids, _ = select_jobs(Selection(user="alice", partition="kempner", days=1), None)
    assert len(ids) == 200
    assert capsys.readouterr().err == ""


def test_a_broad_selection_is_named_before_the_batches_start(monkeypatch, capsys):
    monkeypatch.setattr(slurm, "run_capture",
                        lambda *a, **k: _rows(slurm.LARGE_SELECTION))
    ids, _ = select_jobs(Selection(user=None, all_users=True), None)
    err = capsys.readouterr().err
    assert len(ids) == slurm.LARGE_SELECTION
    assert "%d jobs is a broad selection" % slurm.LARGE_SELECTION in err
    assert "stay in memory" in err
    assert "-D 1 for a single day" in err
    assert ids[0] == "100"


def test_the_breadth_note_offers_only_narrowings_not_already_in_use(monkeypatch, capsys):
    monkeypatch.setattr(slurm, "run_capture",
                        lambda *a, **k: _rows(slurm.LARGE_SELECTION))
    select_jobs(Selection(user="alice", partition="kempner", days=1, lastn=None), None)
    err = capsys.readouterr().err
    assert "-p PARTITION" not in err
    assert "-D 1" not in err
    assert "-N to take only the newest N" in err


def test_the_breadth_note_offers_only_a_smaller_n_under_lastn(monkeypatch, capsys):
    monkeypatch.setattr(slurm, "run_capture",
                        lambda *a, **k: _rows(slurm.LARGE_SELECTION))
    select_jobs(Selection(user="alice", lastn=slurm.LARGE_SELECTION), None)
    err = capsys.readouterr().err
    assert "a smaller -N" in err
    assert "window" not in err and "-p PARTITION" not in err


def test_the_breadth_note_does_not_respell_an_explicit_window(monkeypatch, capsys):
    monkeypatch.setattr(slurm, "run_capture",
                        lambda *a, **k: _rows(slurm.LARGE_SELECTION))
    select_jobs(Selection(user=None, all_users=True, starttime="now-1hours",
                          endtime="now"), None)
    err = capsys.readouterr().err
    assert "-S/-E" not in err and "-D 1" not in err
    assert "a shorter window" in err


def test_select_jobs_lastn(monkeypatch):
    monkeypatch.setattr(slurm, "run_capture",
                        lambda *a, **k: "100|COMPLETED\n101|COMPLETED\n")
    ids, desc = select_jobs(Selection(user="alice", lastn=1), None)
    assert ids == ["101"]
    assert desc == "last 1 job, completed"


def test_lastn_stops_after_one_day_when_that_is_enough(monkeypatch):
    windows = []

    def fake(cmd, *a, **k):
        windows.append((cmd[cmd.index("-S") + 1], cmd[cmd.index("-E") + 1]))
        return "100|COMPLETED\n101|COMPLETED\n"

    monkeypatch.setattr(slurm, "run_capture", fake)
    selection = Selection(user="alice", lastn=1)
    ids, _desc = select_jobs(selection, None)
    assert ids == ["101"]
    assert len(windows) == 1
    start, end = windows[0]
    span = time.mktime(time.strptime(end, TIMESTAMP_FORMAT)) - \
        time.mktime(time.strptime(start, TIMESTAMP_FORMAT))
    assert abs(span - 86400) < 5
    assert (selection.starttime, selection.endtime) == (start, end)


A_JUNE_NOON = 1781524800.0


def test_each_step_queries_exactly_one_day_further_back(monkeypatch):
    monkeypatch.setattr(time, "time", lambda: A_JUNE_NOON)
    spans, starts = [], []

    def fake(cmd, *a, **k):
        start, end = cmd[cmd.index("-S") + 1], cmd[cmd.index("-E") + 1]
        starts.append(start)
        spans.append(time.mktime(time.strptime(end, TIMESTAMP_FORMAT)) -
                     time.mktime(time.strptime(start, TIMESTAMP_FORMAT)))
        return ""

    monkeypatch.setattr(slurm, "run_capture", fake)
    selection = Selection(user="alice", lastn=1)
    select_jobs(selection, None)
    assert len(spans) == slurm.DEFAULT_LOOKBACK_DAYS
    assert all(abs(span - 86400) < 5 for span in spans)
    assert starts == sorted(starts, reverse=True)


def test_lastn_walks_back_until_it_has_enough(monkeypatch):
    calls = []

    def fake(cmd, *a, **k):
        calls.append(cmd[cmd.index("-S") + 1])
        return "100|COMPLETED\n101|COMPLETED\n" if len(calls) >= 3 else ""

    monkeypatch.setattr(slurm, "run_capture", fake)
    selection = Selection(user="alice", lastn=2)
    ids, _desc = select_jobs(selection, None)
    assert ids == ["100", "101"]
    assert len(calls) == 3
    span = time.mktime(time.strptime(selection.endtime, TIMESTAMP_FORMAT)) - \
        time.mktime(time.strptime(selection.starttime, TIMESTAMP_FORMAT))
    assert abs(span - 3 * 86400) < 5


def test_older_days_are_prepended_so_the_newest_are_kept(monkeypatch):
    days = []

    def fake(cmd, *a, **k):
        days.append(1)
        return {1: "300|COMPLETED\n", 2: "200|COMPLETED\n"}.get(len(days), "100|COMPLETED\n")

    monkeypatch.setattr(slurm, "run_capture", fake)
    ids, _desc = select_jobs(Selection(user="alice", lastn=2), None)
    assert ids == ["200", "300"]


def test_a_job_spanning_two_days_is_not_counted_twice(monkeypatch):
    def fake(cmd, *a, **k):
        return "100|COMPLETED\n"

    monkeypatch.setattr(slurm, "run_capture", fake)
    ids, _desc = select_jobs(Selection(user="alice", lastn=3), None)
    assert ids == ["100"]


def test_lastn_keeps_a_narrow_answer_when_a_wider_query_times_out(monkeypatch):
    calls = []

    def fake(cmd, *a, **k):
        calls.append(1)
        if len(calls) == 1:
            return "100|COMPLETED\n"
        raise ScopeError("sacct query timed out after 60s")

    monkeypatch.setattr(slurm, "run_capture", fake)
    ids, _desc = select_jobs(Selection(user="alice", lastn=5), None)
    assert ids == ["100"]
    assert len(calls) == 2


def test_lastn_still_raises_when_even_the_narrowest_window_fails(monkeypatch):
    def boom(*a, **k):
        raise ScopeError("sacct query timed out after 60s")

    monkeypatch.setattr(slurm, "run_capture", boom)
    with pytest.raises(ScopeError, match="timed out"):
        select_jobs(Selection(user="alice", lastn=5), None)


def test_select_jobs_days_desc(monkeypatch):
    monkeypatch.setattr(slurm, "run_capture", lambda *a, **k: "100|COMPLETED\n")
    ids, desc = select_jobs(
        Selection(user="alice", days=3, starttime="2026-01-01T00:00:00", endtime="now"), None)
    assert desc == "last 3 days, completed"


def test_fetch_parses_record(monkeypatch):
    line = _record_line("100", make_jobstats(GPU_STATS),
                        tres="billing=2,cpu=2,gres/gpu=2,mem=16G",
                        account="kempner_demo_lab", partition="kempner_h100")
    monkeypatch.setattr(slurm, "run_capture", lambda *a, **k: line)
    records = fetch(["100"], None)
    record = records["100"]
    assert record.state == "COMPLETED"
    assert record.name == "train"
    assert record.gpus == 2
    assert record.duration == 3600
    assert record.user == "alice"
    assert record.stats == GPU_STATS
    assert record.account == "kempner_demo_lab"
    assert record.partition == "kempner_h100"


def test_fetch_reads_the_card_model_out_of_the_tres_it_already_counts(monkeypatch):
    line = _record_line(
        "100", make_jobstats(GPU_STATS),
        tres="billing=2651,cpu=2,gres/gpu:nvidia_h100_80gb_hbm3=1,gres/gpu=1,mem=8G")
    monkeypatch.setattr(slurm, "run_capture", lambda *a, **k: line)
    record = fetch(["100"], None)["100"]
    assert record.gpu_model == "nvidia_h100_80gb_hbm3"
    assert record.gpus == 1


def test_a_cpu_job_has_no_card_model(monkeypatch):
    line = _record_line("100", make_jobstats(CPU_STATS), tres="cpu=8,mem=64G,node=1")
    monkeypatch.setattr(slurm, "run_capture", lambda *a, **k: line)
    assert fetch(["100"], None)["100"].gpu_model == ""


def test_the_field_list_and_the_parser_agree_on_how_many_fields():
    assert slurm.FETCH_FIELD_COUNT == len(slurm.FETCH_FIELDS.split(","))
    assert slurm.FETCH_FIELDS.split(",")[-1] == "AdminComment"
    records = {}
    slurm._parse_fetch_lines(_record_line("100", make_jobstats(GPU_STATS)), records)
    assert list(records) == ["100"]


def test_fetch_empty():
    assert fetch([], None) == {}


def test_fetch_aliases_array_base_id(monkeypatch):
    line = _record_line("18114115", make_jobstats(GPU_STATS), name="arr",
                        elapsed="00:10:00", end="2020-01-01T00:10:00")
    monkeypatch.setattr(slurm, "run_capture", lambda *a, **k: line)
    records = fetch(["18114115_[0-719%64]"], None)
    assert "18114115_[0-719%64]" in records
    assert records["18114115_[0-719%64]"].state == "COMPLETED"


def _record_line(jobid: str, summary: str, name: str = "train",
                 tres: str = "gres/gpu=1", elapsed: str = "01:00:00",
                 end: str = "2020-01-01T01:00:00",
                 account: str = "kempner_lab", partition: str = "gpu",
                 qos: str = "normal", submit: str = "2019-12-31T23:00:00",
                 eligible: str = "2019-12-31T23:30:00",
                 start: str = "2020-01-01T00:00:00",
                 timelimit: str = "1-00:00:00", nodelist: str = "node01",
                 state: str = "COMPLETED") -> str:
    fields = [jobid, state, name, elapsed, "1", tres,
              start, end, jobid, "odyssey", "alice",
              account, partition, qos, submit, eligible, timelimit, nodelist, summary]
    assert len(fields) == slurm.FETCH_FIELD_COUNT, (
        "this helper builds %d fields; FETCH_FIELDS asks sacct for %d"
        % (len(fields), slurm.FETCH_FIELD_COUNT))
    return slurm.FETCH_DELIMITER.join(fields) + "\n"


def _fake_fetch_run_capture(calls, summary):
    def fake(cmd, timeout, what, soft=False):
        assert cmd[:2] == ["sacct", "-j"]
        assert len(cmd[2]) <= slurm.JOBID_ARG_LIMIT
        ids = cmd[2].split(",")
        calls.append(ids)
        return "".join(_record_line(jid, summary) for jid in ids)
    return fake


def test_chunk_jobids_empty():
    assert slurm.chunk_jobids([], 64) == []


def test_chunk_jobids_single_oversized_id():
    assert slurm.chunk_jobids(["a" * 100], 8) == [["a" * 100]]


def test_chunk_jobids_boundary():
    assert slurm.chunk_jobids(["aaa", "bbb"], 7) == [["aaa", "bbb"]]
    assert slurm.chunk_jobids(["aaa", "bbb", "c"], 7) == [["aaa", "bbb"], ["c"]]


def test_chunk_jobids_preserves_order_and_membership():
    ids = [str(1000 + i) for i in range(100)]
    chunks = slurm.chunk_jobids(ids, 16)
    assert [jid for chunk in chunks for jid in chunk] == ids
    assert all(len(",".join(chunk)) <= 16 for chunk in chunks)


def test_chunk_jobids_max_count():
    ids = ["1", "2", "3", "4", "5"]
    assert slurm.chunk_jobids(ids, 1024, max_count=2) == [["1", "2"], ["3", "4"], ["5"]]
    assert slurm.chunk_jobids(["aaa", "bbb", "ccc"], 7, max_count=10) == [["aaa", "bbb"], ["ccc"]]


def test_fetch_chunks_large_id_list(monkeypatch):
    ids = [str(10_000_000 + i) for i in range(4_000)]
    summary = make_jobstats(GPU_STATS)
    calls = []
    monkeypatch.setattr(slurm, "run_capture", _fake_fetch_run_capture(calls, summary))
    records = fetch(ids, None)
    assert len(calls) >= 2
    assert [jid for chunk in calls for jid in chunk] == ids
    assert len(records) == len(ids)
    assert records["10000000"].state == "COMPLETED"
    assert records["10003999"].state == "COMPLETED"


def test_fetch_merges_records_across_chunks(monkeypatch):
    monkeypatch.setattr(slurm, "JOBID_ARG_LIMIT", 8)
    summary = make_jobstats(GPU_STATS)

    def fake(cmd, timeout, what, soft=False):
        jid = cmd[2]
        assert "," not in jid
        return _record_line(jid, summary, name="job-%s" % jid)

    monkeypatch.setattr(slurm, "run_capture", fake)
    records = fetch(["10000001", "10000002"], None)
    assert records["10000001"].name == "job-10000001"
    assert records["10000002"].name == "job-10000002"


def test_fetch_array_alias_survives_chunking(monkeypatch):
    monkeypatch.setattr(slurm, "JOBID_ARG_LIMIT", 8)
    summary = make_jobstats(GPU_STATS)

    def fake(cmd, timeout, what, soft=False):
        return _record_line(cmd[2], summary)

    monkeypatch.setattr(slurm, "run_capture", fake)
    records = fetch(["18114115_[0-719%64]", "99999999"], None)
    assert "18114115_[0-719%64]" in records
    assert records["99999999"].state == "COMPLETED"


def test_fetch_small_list_single_call(monkeypatch, capsys):
    summary = make_jobstats(GPU_STATS)
    calls = []
    monkeypatch.setattr(slurm, "run_capture", _fake_fetch_run_capture(calls, summary))
    records = fetch(["100", "101"], None)
    assert len(calls) == 1
    assert len(records) == 2
    assert capsys.readouterr().err == ""


def test_fetch_progress_notes(monkeypatch, capsys):
    monkeypatch.setattr(slurm, "JOBID_ARG_LIMIT", 8)
    summary = make_jobstats(GPU_STATS)

    def fake(cmd, timeout, what, soft=False):
        return _record_line(cmd[2], summary)

    monkeypatch.setattr(slurm, "run_capture", fake)
    fetch(["10000001", "10000002"], None)
    err = capsys.readouterr().err
    assert "2 jobs selected; fetching sacct data in 2 batches" in err
    assert "batch 1/2" not in err
    assert "batch 2/2 done (2/2 jobs)" in err


def _at(stamp: str) -> str:
    return time.strftime(TIMESTAMP_FORMAT, time.strptime(stamp, TIMESTAMP_FORMAT))


def test_a_one_day_window_is_a_single_slice():
    slices = slurm.window_slices(_at("2026-08-10T00:00:00"), _at("2026-08-11T00:00:00"))
    assert slices == [("2026-08-10T00:00:00", "2026-08-11T00:00:00")]


def test_a_week_is_seven_slices_that_meet_without_overlapping():
    slices = slurm.window_slices(_at("2026-08-04T00:00:00"), _at("2026-08-11T00:00:00"))
    assert len(slices) == 7
    assert all(a[1] == b[0] for a, b in zip(slices, slices[1:]))
    assert (slices[0][0], slices[-1][1]) == ("2026-08-04T00:00:00", "2026-08-11T00:00:00")


def test_a_ragged_window_keeps_its_ends():
    slices = slurm.window_slices(_at("2026-08-09T06:00:00"), _at("2026-08-11T09:30:00"))
    assert (slices[0][0], slices[-1][1]) == ("2026-08-09T06:00:00", "2026-08-11T09:30:00")
    assert len(slices) == 3


@pytest.mark.parametrize("start,end", [
    ("now-30days", "now"),
    ("2026-08-10", "2026-08-11"),
])
def test_a_window_that_cannot_be_read_is_left_whole(start, end):
    assert slurm.window_slices(start, end) == [(start, end)]


def test_an_inverted_or_empty_window_is_one_slice():
    same = _at("2026-08-10T00:00:00")
    assert slurm.window_slices(same, same) == [(same, same)]
    assert len(slurm.window_slices(_at("2026-08-11T00:00:00"), same)) == 1


def _window_stub(monkeypatch, by_slice, calls=None):
    summary = make_jobstats(GPU_STATS)

    def fake(cmd, timeout, what, soft=False):
        assert cmd[:2] == ["sacct", "-X"], cmd
        start = cmd[cmd.index("-S") + 1]
        if calls is not None:
            calls.append(start)
        ids = by_slice.get(start)
        if ids is None:
            return None
        return "".join(_record_line(j, summary) for j in ids)

    monkeypatch.setattr(slurm, "run_capture", fake)


def _week(**by_day):
    return {"2026-08-0%dT00:00:00" % (4 + int(k[1:])): v for k, v in by_day.items()}


def _selection():
    return Selection(user="alice", starttime=_at("2026-08-04T00:00:00"),
                     endtime=_at("2026-08-11T00:00:00"))


def test_fetch_window_yields_one_slice_at_a_time(monkeypatch):
    calls = []
    _window_stub(monkeypatch, _week(d0=["100"], d1=["101"], d2=["102"]), calls)
    chunks = list(slurm.fetch_window(_selection(), None))
    assert [ids for ids, _r in chunks] == [["100"], ["101"], ["102"]]
    assert len(calls) == 7


def test_one_slice_is_still_streamed_in_chunks(monkeypatch):
    monkeypatch.setattr(slurm, "STREAM_CHUNK", 3)
    ids = ["10%02d" % i for i in range(7)]
    _window_stub(monkeypatch, _week(d0=ids))
    chunks = list(slurm.fetch_window(_selection(), None))
    assert [len(batch) for batch, _r in chunks] == [3, 3, 1]
    assert [j for batch, _r in chunks for j in batch] == ids
    assert all(set(recs) == set(batch) for batch, recs in chunks)


def test_fetch_window_records_are_per_slice_not_cumulative(monkeypatch):
    _window_stub(monkeypatch, _week(d0=["100"], d1=["101"]))
    chunks = list(slurm.fetch_window(_selection(), None))
    assert list(chunks[0][1]) == ["100"]
    assert list(chunks[1][1]) == ["101"]


def test_fetch_window_dedups_a_job_that_spans_a_boundary(monkeypatch):
    _window_stub(monkeypatch, _week(d0=["100", "200"], d1=["200", "201"]))
    chunks = list(slurm.fetch_window(_selection(), None))
    assert [ids for ids, _r in chunks] == [["100", "200"], ["201"]]


def test_fetch_window_skips_a_job_that_has_not_finished(monkeypatch):
    summary = make_jobstats(GPU_STATS)

    def fake(cmd, timeout, what, soft=False):
        if cmd[cmd.index("-S") + 1] != "2026-08-04T00:00:00":
            return ""
        return _record_line("100", summary) + _record_line("101", summary, state="RUNNING")

    monkeypatch.setattr(slurm, "run_capture", fake)
    chunks = list(slurm.fetch_window(_selection(), None))
    assert [ids for ids, _r in chunks] == [["100"]]


@pytest.mark.parametrize("floor,expected_ids,expected_tally", [
    (3600, [], (0, 1)),
    (0, ["100"], (1, 0)),
])
def test_fetch_window_counts_a_never_started_job_as_zero_runtime(
        monkeypatch, floor, expected_ids, expected_tally):
    summary = make_jobstats(GPU_STATS)

    def fake(cmd, timeout, what, soft=False):
        return _record_line("100", summary, start="Unknown",
                            elapsed="00:00:00", state="CANCELLED")

    monkeypatch.setattr(slurm, "run_capture", fake)
    selection = Selection(user="alice", starttime=_at("2026-08-10T00:00:00"),
                          endtime=_at("2026-08-11T00:00:00"), min_elapsed=floor)
    slurm.reset_floor_tally()
    chunks = list(slurm.fetch_window(selection, None))
    assert [jid for ids, _records in chunks for jid in ids] == expected_ids
    assert slurm.floor_tally() == expected_tally


def test_a_failed_slice_is_named_and_the_rest_still_arrive(monkeypatch, capsys):
    _window_stub(monkeypatch, _week(d0=["100"], d2=["102"]))
    chunks = list(slurm.fetch_window(_selection(), None))
    assert [ids for ids, _r in chunks] == [["100"], ["102"]]
    err = capsys.readouterr().err
    assert "that span is missing from this report" in err
    assert "2026-08-05" in err


def test_a_single_slice_window_says_nothing(monkeypatch, capsys):
    _window_stub(monkeypatch, {"2026-08-10T00:00:00": ["100"]})
    selection = Selection(user="alice", starttime=_at("2026-08-10T00:00:00"),
                          endtime=_at("2026-08-11T00:00:00"))
    assert [ids for ids, _r in slurm.fetch_window(selection, None)] == [["100"]]
    assert capsys.readouterr().err == ""


def test_the_window_fetch_and_the_id_listing_select_the_same_jobs(monkeypatch):
    selection = Selection(user="alice", partition="kempner", account="lab",
                          state="failed", starttime="2026-08-04T00:00:00",
                          endtime="2026-08-05T00:00:00")
    listing = slurm._select_cmd(selection, *selection.window())
    fetching = slurm._window_fetch_cmd(selection, *selection.window())
    assert listing[:listing.index("--noheader")] == fetching[:fetching.index("--noheader")]
    assert "-r" in fetching and "kempner" in fetching
    assert "-X" in fetching


def test_fetch_chunks_empty():
    assert list(slurm.fetch_chunks([], None)) == []


def test_fetch_chunks_single_chunk_no_notes(monkeypatch, capsys):
    summary = make_jobstats(GPU_STATS)
    calls = []
    monkeypatch.setattr(slurm, "run_capture", _fake_fetch_run_capture(calls, summary))
    chunks = list(slurm.fetch_chunks(["100", "101"], None))
    assert len(chunks) == 1
    ready, records = chunks[0]
    assert ready == ["100", "101"]
    assert "100" in records and "101" in records
    assert len(calls) == 1
    assert capsys.readouterr().err == ""


def test_fetch_chunks_yields_per_batch_in_order(monkeypatch):
    monkeypatch.setattr(slurm, "JOBID_ARG_LIMIT", 8)
    summary = make_jobstats(GPU_STATS)

    def fake(cmd, timeout, what, soft=False):
        assert "," not in cmd[2]
        return _record_line(cmd[2], summary)

    monkeypatch.setattr(slurm, "run_capture", fake)
    chunks = list(slurm.fetch_chunks(["10000001", "10000002"], None))
    assert [ready for ready, _ in chunks] == [["10000001"], ["10000002"]]
    assert "10000001" in chunks[1][1] and "10000002" in chunks[1][1]


def test_fetch_chunks_alias_applied_at_yield(monkeypatch):
    monkeypatch.setattr(slurm, "JOBID_ARG_LIMIT", 8)
    summary = make_jobstats(GPU_STATS)

    def fake(cmd, timeout, what, soft=False):
        return _record_line(cmd[2], summary)

    monkeypatch.setattr(slurm, "run_capture", fake)
    chunks = list(slurm.fetch_chunks(["18114115_[0-719%64]", "99999999"], None))
    ready, records = chunks[0]
    assert ready == ["18114115_[0-719%64]"]
    assert "18114115_[0-719%64]" in records


def test_fetch_chunks_prefix_preserves_global_order(monkeypatch):
    monkeypatch.setattr(slurm, "JOBID_ARG_LIMIT", 8)
    summary = make_jobstats(GPU_STATS)

    def fake(cmd, timeout, what, soft=False):
        return _record_line(cmd[2], summary)

    monkeypatch.setattr(slurm, "run_capture", fake)
    requested = ["18114115_[0-9]", "99999999", "18114115_[10-19]"]
    chunks = list(slurm.fetch_chunks(requested, None))
    assert [ready for ready, _ in chunks] == [
        ["18114115_[0-9]"], ["99999999", "18114115_[10-19]"]]


def test_fetch_chunks_progress_notes(monkeypatch, capsys):
    monkeypatch.setattr(slurm, "JOBID_ARG_LIMIT", 8)
    summary = make_jobstats(GPU_STATS)

    def fake(cmd, timeout, what, soft=False):
        return _record_line(cmd[2], summary)

    monkeypatch.setattr(slurm, "run_capture", fake)
    list(slurm.fetch_chunks(["10000001", "10000002"], None))
    err = capsys.readouterr().err
    assert "2 jobs selected; fetching sacct data in 2 batches" in err
    assert "batch 1/2" not in err
    assert "batch 2/2 done (2/2 jobs)" in err


def test_fetch_chunks_uses_jobs_per_chunk(monkeypatch):
    monkeypatch.setattr(slurm, "JOBS_PER_CHUNK", 2)
    summary = make_jobstats(GPU_STATS)
    calls = []
    monkeypatch.setattr(slurm, "run_capture", _fake_fetch_run_capture(calls, summary))
    list(slurm.fetch_chunks(["1", "2", "3", "4", "5"], None))
    assert [len(c) for c in calls] == [2, 2, 1]


def test_fetch_chunks_notes_throttled(monkeypatch, capsys):
    monkeypatch.setattr(slurm, "JOBS_PER_CHUNK", 1)
    monkeypatch.setattr(slurm, "NOTE_EVERY", 2)
    summary = make_jobstats(GPU_STATS)

    def fake(cmd, timeout, what, soft=False):
        return _record_line(cmd[2], summary)

    monkeypatch.setattr(slurm, "run_capture", fake)
    list(slurm.fetch_chunks(["1", "2", "3", "4"], None))
    err = capsys.readouterr().err
    assert "4 jobs selected; fetching sacct data in 4 batches" in err
    assert "batch 2/4 done (2/4 jobs)" in err
    assert "batch 4/4 done (4/4 jobs)" in err
    assert "batch 1/4" not in err and "batch 3/4" not in err


def test_fetch_chunks_final_note_always_prints(monkeypatch, capsys):
    monkeypatch.setattr(slurm, "JOBS_PER_CHUNK", 1)
    summary = make_jobstats(GPU_STATS)

    def fake(cmd, timeout, what, soft=False):
        return _record_line(cmd[2], summary)

    monkeypatch.setattr(slurm, "run_capture", fake)
    list(slurm.fetch_chunks(["1", "2", "3"], None))
    err = capsys.readouterr().err
    assert "batch 3/3 done (3/3 jobs)" in err
    assert "batch 1/3" not in err and "batch 2/3" not in err


def test_run_capture_oserror_raises_jobscope_error(monkeypatch):
    def boom(*a, **k):
        raise OSError(errno.E2BIG, "Argument list too long")

    monkeypatch.setattr(slurm.subprocess, "Popen", boom)
    with pytest.raises(ScopeError) as exc, slurm.hints_for(slurm.SCOPE_HINTS):
        run_capture(["sacct", "-j", "1"], None, "sacct query")
    assert "narrow" in str(exc.value).lower()


def test_run_capture_oserror_soft_returns_none(monkeypatch):
    def boom(*a, **k):
        raise OSError(errno.E2BIG, "Argument list too long")

    monkeypatch.setattr(slurm.subprocess, "Popen", boom)
    assert run_capture(["sacct", "-j", "1"], None, "sacct query", soft=True) is None


def test_the_state_filter_is_always_passed_to_sacct(monkeypatch):
    seen = {}

    def fake(cmd, *a, **k):
        seen["cmd"] = cmd
        return "100|COMPLETED\n"

    monkeypatch.setattr(slurm, "run_capture", fake)
    select_jobs(Selection(user="alice"), None)
    assert "-s" in seen["cmd"]
    assert seen["cmd"][seen["cmd"].index("-s") + 1] == "COMPLETED"
    select_jobs(Selection(user="alice", state="failed,timeout"), None)
    passed = seen["cmd"][seen["cmd"].index("-s") + 1].split(",")
    assert "TIMEOUT" in passed and "FAILED" in passed and "COMPLETED" not in passed


def test_state_groups_are_separable_and_composable():
    from sgpu.scope.slurm import states_for
    assert states_for("completed") == ("COMPLETED",)
    assert "TIMEOUT" not in states_for("failed")
    assert set(states_for("failed,timeout")) == set(states_for("failed")) | set(
        states_for("timeout"))
    assert set(states_for("all")) > set(states_for("failed,timeout"))
    for live in ("running", "RUNNING", "pending"):
        with pytest.raises(ScopeError, match="sgpu scope running"):
            states_for(live)
    with pytest.raises(ScopeError, match="unknown"):
        states_for("nonsense")


def test_the_canceled_group_also_answers_to_the_slurm_state_name():
    from sgpu.scope.slurm import states_for
    assert states_for("canceled") == ("CANCELLED", "PREEMPTED", "REVOKED")
    assert states_for("CANCELLED") == states_for("canceled")
    assert states_for("completed,cancelled") == ("COMPLETED", "CANCELLED", "PREEMPTED",
                                                 "REVOKED")


@pytest.mark.parametrize("text,expected", [
    ("n1", ("n1",)),
    ("n1,n2", ("n1", "n2")),
    ("holygpu8a[05304,06504]", ("holygpu8a05304", "holygpu8a06504")),
    ("node[1-3]", ("node1", "node2", "node3")),
    ("node[08-11]", ("node08", "node09", "node10", "node11")),
    ("n[1-2,5]", ("n1", "n2", "n5")),
    ("a[1-2]x", ("a1x", "a2x")),
    ("n1,m[2-3],p9", ("n1", "m2", "m3", "p9")),
])
def test_a_nodelist_expands_without_a_subprocess(text, expected, monkeypatch):
    monkeypatch.setattr(slurm, "run_capture",
                        lambda *a, **k: pytest.fail("should not have forked scontrol"))
    slurm._HOSTLIST.clear()
    assert slurm.expand_nodelist(text) == expected


@pytest.mark.parametrize("text", [
    "node[a-c]",
    "node[3-1]",
    "a[1-2]b[3-4]",
    "node[[1-2]]",
])
def test_a_form_the_parser_cannot_be_sure_of_falls_back(text, monkeypatch):
    assert slurm._expand_ranges(text) is None
    called = []
    monkeypatch.setattr(slurm, "run_capture",
                        lambda *a, **k: called.append(1) or "fallback1 fallback2")
    slurm._HOSTLIST.clear()
    assert slurm.expand_nodelist(text) == ("fallback1", "fallback2")
    assert called, "the declined form has to reach scontrol"


def test_an_expanded_nodelist_is_cached(monkeypatch):
    slurm._HOSTLIST.clear()
    assert slurm.expand_nodelist("n[1-2]") == ("n1", "n2")
    monkeypatch.setattr(slurm, "run_capture",
                        lambda *a, **k: pytest.fail("cached, so nothing to re-read"))
    assert slurm.expand_nodelist("n[1-2]") == ("n1", "n2")


def test_a_parsed_record_carries_its_qos():
    records = {}
    slurm._parse_fetch_lines(
        _record_line("100", make_jobstats(GPU_STATS), qos="kemp_gpu64_id46"), records)
    assert records["100"].qos == "kemp_gpu64_id46"


def test_admincomment_is_the_last_field_asked_for():
    asked = slurm.FETCH_FIELDS.split(",")
    assert asked[-1] == "AdminComment"
    assert asked.count("AdminComment") == 1
    for field in ("QOS", "Account", "Partition", "Submit", "Eligible", "Timelimit",
                  "NodeList"):
        assert field in asked, "%s is no longer fetched" % field
        assert asked.index(field) < len(asked) - 1


def test_a_pipe_inside_the_admin_comment_still_survives_the_new_field():
    records = {}
    blob = "JS1:abc|def|ghi"
    slurm._parse_fetch_lines(_record_line("101", blob, qos="normal"), records)
    assert list(records) == ["101"]
    assert records["101"].qos == "normal", "the qos field took part of the blob"


def _one_day():
    return Selection(user="alice", starttime=_at("2026-08-02T00:00:00"),
                     endtime=_at("2026-08-03T00:00:00"))


@pytest.mark.parametrize("name", ["train|fold", "a|b|c", "train\x0cfold",
                                  "train" + chr(0x2028) + "fold"])
@pytest.mark.parametrize("way", ["job IDs", "window"])
def test_a_job_name_with_a_pipe_or_a_line_break_moves_no_field(monkeypatch, capsys, name, way):
    row = gpu_row("100", JobName=name, AdminComment=make_jobstats(GPU_STATS))
    monkeypatch.setattr(slurm, "run_capture", lambda cmd, *a, **k: answer(cmd, [row]))
    if way == "window":
        records = dict(found for _ids, chunk in slurm.fetch_window(_one_day(), None)
                       for found in chunk.items())
    else:
        records = fetch(["100"], None)
    record = records["100"]
    assert (record.name, record.gpus, record.jobid_raw, record.user, record.qos,
            record.nodelist) == (name, 4, "100", "alice", "normal", "node01")
    assert (record.start, record.end) == (epoch("2026-08-02T00:00:00"),
                                          epoch("2026-08-02T01:00:00"))
    assert record.stats, "the admin comment lost its place"
    assert capsys.readouterr().err == ""


def test_a_line_that_is_not_one_whole_record_is_refused_and_named(monkeypatch, capsys):
    def fake(cmd, *a, **k):
        cut = delimiter_of(cmd)
        return answer(cmd, [gpu_row("100"), gpu_row("101", JobName="a%sb" % cut),
                            gpu_row("102", Start="yesterday"),
                            gpu_row("104", AllocTRES="4 GPUs")]) + "103%sCOMPLETED\n" % cut

    monkeypatch.setattr(slurm, "run_capture", fake)
    records = fetch(["100", "101", "102", "103", "104"], None)
    assert sorted(records) == ["100"], "a record was read with its fields moved"
    err = capsys.readouterr().err
    assert "4 sacct record(s) could not be read and are left out" in err, err
    for said in ("job 101 has %d fields, not %d" % (slurm.FETCH_FIELD_COUNT + 1,
                                                    slurm.FETCH_FIELD_COUNT),
                 "job 102: Start is not a time", "job 104: AllocTRES is not a TRES list"):
        assert said in err, err
    assert "and 1 more" in err, "a fourth problem was not counted"


def test_a_parsed_record_carries_its_current_placement():
    records = {}
    slurm._parse_fetch_lines(
        _record_line("100", make_jobstats(GPU_STATS), nodelist="holygpu8a[11502,11403]"),
        records)
    assert records["100"].nodelist == "holygpu8a[11502,11403]"
    assert records["100"].gpus_by_node is None, "accounting does not say where each GPU is"


@pytest.mark.parametrize("tres,sharing", [
    ("cpu=4,gres/gpu=1,mem=16G,node=1", ()),
    ("cpu=4,gres/gpu=1,gres/shard=2,mem=16G,node=1", ("shard",)),
    ("cpu=4,gres/mps=50,gres/shard:a100=2,node=1", ("mps", "shard")),
    ("cpu=4,gres/gpu:shardy=1,node=1", ()),
], ids=["whole-gpu", "shard", "mps-and-typed-shard", "type-named-like-a-shard"])
def test_a_parsed_record_names_any_gpu_sharing(tres, sharing):
    records = {}
    slurm._parse_fetch_lines(_record_line("100", make_jobstats(GPU_STATS), tres=tres), records)
    assert records["100"].gpu_sharing == sharing


def test_the_default_qos_is_empty_rather_than_a_guess():
    assert slurm.JobRecord.__dataclass_fields__["qos"].default == ""


def test_a_parsed_record_carries_both_ends_of_the_wait():
    records = {}
    slurm._parse_fetch_lines(
        _record_line("200", make_jobstats(GPU_STATS),
                     submit="2020-01-01T09:00:00",
                     eligible="2020-01-01T09:30:00",
                     start="2020-01-01T10:00:00"), records)
    record = records["200"]
    assert record.submitted == slurm.epoch("2020-01-01T09:00:00")
    assert record.eligible == slurm.epoch("2020-01-01T09:30:00")


def test_the_wait_is_measured_from_eligible_not_from_submit():
    records = {}
    slurm._parse_fetch_lines(
        _record_line("201", make_jobstats(GPU_STATS),
                     submit="2020-01-01T00:00:00",
                     eligible="2020-01-01T09:30:00",
                     start="2020-01-01T10:00:00"), records)
    assert records["201"].queue_wait == 1800


def test_a_job_with_no_eligible_time_has_no_wait_rather_than_a_guess():
    records = {}
    slurm._parse_fetch_lines(
        _record_line("202", make_jobstats(GPU_STATS), eligible="Unknown"), records)
    assert records["202"].eligible is None
    assert records["202"].queue_wait is None


def test_a_job_that_never_started_has_no_wait():
    record = slurm.JobRecord(
        jobid="1", state="CANCELLED", name="x", runtime="-", nodes="1", gpus=0,
        stats={}, start=None, end=0, duration=None, jobid_raw="1", cluster="",
        user="alice", eligible=1000)
    assert record.queue_wait is None


def test_the_wait_is_never_negative():
    record = slurm.JobRecord(
        jobid="1", state="COMPLETED", name="x", runtime="-", nodes="1", gpus=0,
        stats={}, start=1000, end=2000, duration=1000, jobid_raw="1", cluster="",
        user="alice", eligible=1500)
    assert record.queue_wait == 0


def test_a_job_that_started_at_once_waits_zero_not_nothing():
    records = {}
    slurm._parse_fetch_lines(
        _record_line("203", make_jobstats(GPU_STATS),
                     eligible="2020-01-01T00:00:00",
                     start="2020-01-01T00:00:00"), records)
    assert records["203"].queue_wait == 0


@pytest.mark.parametrize("jobid", spelled("204"), ids=ascii)
def test_a_sacct_job_id_in_digits_other_than_ascii_is_no_record(jobid):
    records: dict = {}
    problems = slurm._parse_fetch_lines(_record_line(jobid, make_jobstats(GPU_STATS)), records)
    assert records == {}
    assert problems == ["a line of sacct's answer: JobID is not a job ID"]


@pytest.mark.parametrize("elapsed", spelled("01:00:00"), ids=ascii)
def test_a_sacct_duration_in_digits_other_than_ascii_is_no_record(elapsed):
    records: dict = {}
    problems = slurm._parse_fetch_lines(
        _record_line("205", make_jobstats(GPU_STATS), elapsed=elapsed), records)
    assert records == {}
    assert problems == ["the sacct record of job 205: Elapsed is not a duration"]


@pytest.mark.parametrize("text", spelled("now-2days") + spelled("2020-01-01"), ids=ascii)
def test_a_time_in_digits_other_than_ascii_is_no_timestamp(text):
    assert slurm.as_timestamp(text, now=1577836800) is None


@pytest.mark.parametrize("text", [year + "-01-01T00:00:00" for year in spelled("2020")]
                         + ["2020-01-01T00:00:0" + second for second in spelled("5")],
                         ids=ascii)
def test_a_sacct_time_in_digits_other_than_ascii_is_no_time(text):
    assert epoch(text) is None


def _timed_rows(pairs, first=100):
    return "".join("%d|COMPLETED|%s\n" % (first + i, sec)
                   for i, sec in enumerate(pairs))


def test_the_floor_drops_short_jobs_from_the_listing(monkeypatch):
    slurm.reset_floor_tally()
    monkeypatch.setattr(slurm, "run_capture",
                        lambda *a, **k: _timed_rows([1, 1799, 1800, 7200]))
    ids, _ = select_jobs(Selection(user="alice", days=1, min_elapsed=1800), None)
    assert ids == ["102", "103"], "the floor kept a job under 30m"
    assert slurm.floor_tally() == (2, 2)


def test_no_floor_keeps_everything(monkeypatch):
    slurm.reset_floor_tally()
    monkeypatch.setattr(slurm, "run_capture",
                        lambda *a, **k: _timed_rows([1, 1799, 1800, 7200]))
    ids, _ = select_jobs(Selection(user="alice", days=1, min_elapsed=0), None)
    assert ids == ["100", "101", "102", "103"]


def test_a_job_whose_runtime_cannot_be_read_is_kept(monkeypatch):
    slurm.reset_floor_tally()
    monkeypatch.setattr(slurm, "run_capture",
                        lambda *a, **k: "100|COMPLETED|\n101|COMPLETED\n102|COMPLETED|5\n")
    ids, _ = select_jobs(Selection(user="alice", days=1, min_elapsed=1800), None)
    assert ids == ["100", "101"], "a job with no readable runtime was dropped"


def test_lastn_walks_back_until_n_jobs_clear_the_floor(monkeypatch):
    slurm.reset_floor_tally()
    days = []

    def one_day_each(cmd, *a, **k):
        days.append(1)
        return _timed_rows([60, 7200, 60], first=100 + 10 * len(days))

    monkeypatch.setattr(slurm, "run_capture", one_day_each)
    ids, _ = select_jobs(Selection(user="alice", lastn=3, min_elapsed=1800), None)
    assert len(ids) == 3, "the ladder stopped before it had three passing jobs"
    assert len(days) == 3, "it should have taken three days to find three long jobs"


def test_the_listing_asks_sacct_for_the_runtime(monkeypatch):
    seen = {}

    def capture(cmd, *a, **k):
        seen["cmd"] = cmd
        return ""

    monkeypatch.setattr(slurm, "run_capture", capture)
    select_jobs(Selection(user="alice", days=1), None)
    assert "JobID,State,ElapsedRaw" in seen["cmd"]


def test_an_expired_limit_reads_no_day_of_the_window(monkeypatch):
    now = [0.0]
    limit = limits.TimeLimit(1, clock=lambda: now[0])
    now[0] = 2.0
    monkeypatch.setattr(limits, "_LIMIT", limit)
    calls = []
    _window_stub(monkeypatch, {}, calls)
    assert list(slurm.fetch_window(_selection(), None)) == []
    assert calls == []
    assert limit.unread_slices == 7
    assert limit.stopped


def test_an_expired_limit_fetches_no_named_job_and_counts_them_all(monkeypatch):
    now = [0.0]
    limit = limits.TimeLimit(1, clock=lambda: now[0])
    now[0] = 2.0
    monkeypatch.setattr(limits, "_LIMIT", limit)

    def no_sacct(*args, **kwargs):
        pytest.fail("sacct was called after the limit")

    monkeypatch.setattr(slurm, "run_capture", no_sacct)
    assert list(slurm.fetch_chunks(["100", "100_1", "101"], None)) == []
    assert limit.not_measured == 3
    assert limit.stopped


def test_an_expired_limit_names_the_first_day_not_read(monkeypatch):
    now = [0.0]
    limit = limits.TimeLimit(1, clock=lambda: now[0])
    now[0] = 2.0
    monkeypatch.setattr(limits, "_LIMIT", limit)
    _window_stub(monkeypatch, {})
    assert list(slurm.fetch_window(_selection(), None)) == []
    assert limit.resume_from == "2026-08-04T00:00:00"
    assert limit.window_end == "2026-08-11T00:00:00"
