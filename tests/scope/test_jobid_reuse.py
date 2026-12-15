import datetime

import pytest

from sgpu import _epoch
from sgpu.scope import extra_metric as em
from sgpu.scope import job_ave_stats, slurm
from sgpu.scope import select as select_mod
from sgpu.scope.cli import main
from sgpu.scope.errors import ScopeError

from .conftest import GPU_STATS, make_jobstats

OLD = "2026-03-04T10:00:00"
NEW = "2026-12-08T09:00:00"
_COLLECT = em.collect
F = {name: i for i, name in enumerate(em.FIELDS)}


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


def row(**kw):
    cells = [""] * len(em.FIELDS)
    for name, value in kw.items():
        cells[F[name]] = value
    return cells


def _utc(when):
    return _epoch.formatted("%Y-%m-%dT%H:%M:%SZ", when, utc=True)


def _hidden_on(page, capsys):
    with pytest.raises(SystemExit):
        main(list(page) + ["--help"])
    out = capsys.readouterr().out
    if "hiding " not in out:
        return set()
    footer = out[out.index("hiding "):].split(".\n")[0]
    return {flag.strip() for flag in footer.split(":", 1)[1].split(",")}


@pytest.fixture
def fetch_output(monkeypatch):
    def install(*starts):
        summary = make_jobstats(GPU_STATS)
        text = "".join(_record_line("7", summary, start=start) for start in starts)
        monkeypatch.setattr(slurm, "run_capture", lambda *a, **kw: text)
    return install


@pytest.fixture
def metric_output(monkeypatch):
    monkeypatch.setattr(em, "collect", _COLLECT)

    def install(rows):
        text = "\n".join("|".join(r) for r in rows)
        monkeypatch.setattr(em, "run_capture", lambda *a, **kw: text)
    return install


@pytest.fixture
def cli_fetch(monkeypatch, cpu_record):
    def no_stream(*a, **kw):
        raise AssertionError("fetch_chunks must not be used for explicit job IDs")

    def install(values):
        seen = []

        def fake(ids, timeout, bound=None, starts=None):
            seen.append((ids, timeout, bound))
            assert isinstance(starts, dict)
            starts["111"] = values
            return {"111": cpu_record}

        monkeypatch.setattr(select_mod, "select_jobs", lambda sel, t: (["111"], "1 job ID(s)"))
        monkeypatch.setattr(select_mod, "fetch", fake)
        monkeypatch.setattr(select_mod, "fetch_chunks", no_stream)
        return seen
    return install


def test_fetch_keeps_newest_after_old(fetch_output):
    fetch_output(OLD, NEW)
    starts = {}
    records = slurm.fetch(["7"], None, starts=starts)
    assert records["7"].start == slurm.epoch(NEW)
    assert starts == {"7": [slurm.epoch(NEW), slurm.epoch(OLD)]}


def test_fetch_keeps_newest_before_old(fetch_output):
    fetch_output(NEW, OLD)
    starts = {}
    records = slurm.fetch(["7"], None, starts=starts)
    assert records["7"].start == slurm.epoch(NEW)
    assert starts == {"7": [slurm.epoch(NEW), slurm.epoch(OLD)]}


def test_fetch_bound_picks_old_job(fetch_output):
    fetch_output(OLD, NEW)
    old, new = slurm.epoch(OLD), slurm.epoch(NEW)
    starts = {}
    records = slurm.fetch(["7"], None, bound=(old + new) // 2, starts=starts)
    assert records["7"].start == old
    assert starts == {"7": [old, new]}


def test_fetch_before_both_keeps_newest_and_check_start_explains(fetch_output):
    fetch_output(OLD, NEW)
    old, new = slurm.epoch(OLD), slurm.epoch(NEW)
    starts = {}
    records = slurm.fetch(["7"], None, bound=old - 1, starts=starts)
    assert records["7"].start == new
    assert starts == {"7": [new, old]}
    with pytest.raises(ScopeError) as exc:
        slurm.check_start(starts, old - 1)
    assert str(exc.value) == (
        "job ID 7 has no job started at or before " + _utc(old - 1)
        + "; --start takes one of: " + _utc(new) + ", " + _utc(old)
    )


@pytest.mark.parametrize("offset", [0, 1])
def test_check_start_accepts_kept_job_at_or_before_bound(offset):
    old, new = slurm.epoch(OLD), slurm.epoch(NEW)
    assert slurm.check_start({"7": [old, new]}, old + offset) is None


def test_single_job_has_no_reuse_note(fetch_output, capsys):
    fetch_output(OLD)
    starts = {}
    records = slurm.fetch(["7"], None, starts=starts)
    assert records["7"].start == slurm.epoch(OLD)
    assert starts == {"7": [slurm.epoch(OLD)]}
    slurm.note_other_jobs(starts)
    assert capsys.readouterr() == ("", "")


def test_fetch_unknown_start_uses_submit(monkeypatch):
    summary = make_jobstats(GPU_STATS)
    text = (_record_line("7", summary, start=OLD)
            + _record_line("7", summary, start="Unknown", submit=NEW))
    monkeypatch.setattr(slurm, "run_capture", lambda *a, **kw: text)
    starts = {}
    records = slurm.fetch(["7"], None, starts=starts)
    assert records["7"].start is None
    assert records["7"].submitted == slurm.epoch(NEW)
    assert starts == {"7": [slurm.epoch(NEW), slurm.epoch(OLD)]}


def test_fetch_requests_duplicate_jobids(monkeypatch):
    calls = []

    def fake(cmd, timeout, what, soft=False):
        calls.append(cmd)
        return _record_line("7", make_jobstats(GPU_STATS), start=NEW)

    monkeypatch.setattr(slurm, "run_capture", fake)
    slurm.fetch(["7", "8"], None)
    assert len(calls) == 1
    assert calls[0][:4] == ["sacct", "-j", "7,8", "-D"]


@pytest.mark.parametrize("first,last", [(OLD, NEW), (NEW, OLD)])
def test_window_parser_keeps_later_line(first, last):
    summary = make_jobstats(GPU_STATS)
    records = {}
    problems = slurm._parse_fetch_lines(
        _record_line("7", summary, start=first) + _record_line("7", summary, start=last), records)
    assert problems == []
    assert records["7"].start == slurm.epoch(last)


def test_note_for_one_older_job(capsys):
    old, new = slurm.epoch(OLD), slurm.epoch(NEW)
    slurm.note_other_jobs({"7": [new, old]})
    out, err = capsys.readouterr()
    assert out == ""
    assert "job ID 7 also names 1 older job" in err
    assert "(started " + _epoch.formatted("%Y-%m-%d %H:%M %Z", old) + ")" in err
    assert "see it with" in err
    assert "  sgpu scope 7 --start " + _utc(old) in err.splitlines()


def test_note_for_one_other_job(capsys):
    slurm.note_other_jobs({"7": [slurm.epoch(OLD), slurm.epoch(NEW)]})
    assert "also names 1 other job" in capsys.readouterr().err


def test_note_for_multiple_older_jobs_orders_commands(capsys):
    old, new = slurm.epoch(OLD), slurm.epoch(NEW)
    mid = (old + new) // 2
    slurm.note_other_jobs({"7": [new, mid, old]})
    err = capsys.readouterr().err
    assert "2 older jobs" in err
    assert "see them with" in err
    lines = err.splitlines()
    assert lines.index("  sgpu scope 7 --start " + _utc(mid)) < lines.index(
        "  sgpu scope 7 --start " + _utc(old))


def test_note_for_unknown_start_has_no_command(capsys):
    slurm.note_other_jobs({"7": [slurm.epoch(NEW), 0]})
    err = capsys.readouterr().err
    assert "start unknown" in err
    assert "--start" not in err
    assert "see it" not in err


@pytest.mark.parametrize("text,expected", [
    ("2026-03-04", "date"),
    ("2026-03-04T15:00:00Z", "instant"),
    ("2026-03-04T15:00:00", "instant"),
    ("2026-03-04T15:00", "instant"),
    ("24h", None),
    ("x", None),
    ("2026-13-01", None),
])
def test_utc_bound(text, expected):
    if expected is None:
        assert _epoch.utc_bound(text) is None
    else:
        hour = 0 if expected == "date" else 15
        when = int(datetime.datetime(2026, 3, 4, hour, tzinfo=datetime.timezone.utc).timestamp())
        assert _epoch.utc_bound(text) == when + (86399 if expected == "date" else 0)


@pytest.mark.parametrize("target,expected_cpu,expected_mem", [
    (OLD, 600, 1024),
    (None, 1200, 2048),
    (1, 1200, 2048),
])
def test_collect_selects_allocation_and_its_steps(metric_output, target, expected_cpu, expected_mem):
    metric_output([
        row(JobID="7", Start=OLD, TotalCPU="00:10:00", CPUTime="01:00:00"),
        row(JobID="7.0", TRESUsageInTot="mem=1K"),
        row(JobID="7", Start=NEW, TotalCPU="00:20:00", CPUTime="01:00:00"),
        row(JobID="7.0", TRESUsageInTot="mem=2K"),
    ])
    if target is None:
        got = em.collect(["7"], None)
    else:
        start = slurm.epoch(target) if isinstance(target, str) else target
        got = em.collect(["7"], None, starts={"7": start})
    assert got["7"].total_cpu_s == expected_cpu
    assert got["7"].used_mem_bytes == expected_mem


def test_collect_requests_duplicate_jobids(metric_output, monkeypatch):
    calls = []

    def fake(cmd, timeout, what, soft=False):
        calls.append(cmd)
        return ""

    monkeypatch.setattr(em, "run_capture", fake)
    em.collect(["7", "8"], None)
    assert len(calls) == 1
    assert calls[0][:4] == ["sacct", "-j", "7,8", "-D"]
    assert calls[0][-1].split(",")[-1] == "Start"


def test_collect_drops_step_before_allocation(metric_output):
    metric_output([
        row(JobID="7.0", TRESUsageInTot="mem=99K"),
        row(JobID="7", Start=NEW, TotalCPU="00:20:00"),
        row(JobID="7.0", TRESUsageInTot="mem=2K"),
    ])
    got = em.collect(["7"], None)
    assert got["7"].total_cpu_s == 1200
    assert got["7"].used_mem_bytes == 2048


def test_apply_slurm_host_passes_record_starts(monkeypatch, cpu_record, gpu_record):
    calls = []

    def fake(jobids, timeout, **kwargs):
        calls.append((jobids, timeout, kwargs))
        return {}

    monkeypatch.setattr(em, "collect", fake)
    records = {"7": cpu_record, "8": gpu_record}
    job_ave_stats.apply_slurm_host(records, ["7", "8"], 12, override=True)
    assert calls == [(["7", "8"], 12, {"starts": {"7": cpu_record.start, "8": gpu_record.start}})]


def test_cli_named_job_reports_older_job(cli_fetch, capsys):
    old, new = slurm.epoch(OLD), slurm.epoch(NEW)
    seen = cli_fetch([new, old])
    main(["--cpu", "111"])
    out, err = capsys.readouterr()
    assert "111" in out
    assert "job ID 111 also names 1 older job" in err
    assert "  sgpu scope 111 --start " + _utc(old) in err.splitlines()
    assert len(seen) == 1
    assert seen[0][2] is None


def test_cli_start_passes_utc_bound(cli_fetch):
    bound = _epoch.utc_bound("2026-03-04")
    seen = cli_fetch([bound, slurm.epoch(NEW)])
    main(["--cpu", "111", "--start", "2026-03-04"])
    assert len(seen) == 1
    assert seen[0][2] == bound


def test_cli_start_before_all_jobs_is_error(cli_fetch, capsys):
    cli_fetch([slurm.epoch(NEW)])
    with pytest.raises(SystemExit) as exc:
        main(["--cpu", "111", "--start", "2026-03-04"])
    assert exc.value.code == 1
    assert "sgpu scope: error: job ID 111 has no job started at or before" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [
    ["--start", "2026-03-04"],
    ["111", "112", "--start", "2026-03-04"],
    ["running", "111", "--start", "2026-03-04"],
    ["finished", "-D", "1", "--start", "2026-03-04"],
])
def test_cli_start_requires_one_named_job(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 1
    assert "needs exactly one job ID" in capsys.readouterr().err


def test_cli_start_rejects_relative_time(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["111", "--start", "24h"])
    assert exc.value.code == 1
    assert "--start takes a UTC instant" in capsys.readouterr().err


def test_help_hides_start_unless_one_job_is_named(capsys):
    assert "--start" in _hidden_on(["finished", "-h"], capsys)
    assert "--start" in _hidden_on(["111", "112", "-h"], capsys)
    assert "--start" not in _hidden_on(["111", "-h"], capsys)


def test_fetch_selected_window_uses_window_end(monkeypatch, capsys, cpu_record):
    calls = []

    def fake(ids, timeout, bound=None, starts=None):
        calls.append((ids, timeout, bound, starts))
        return {"5": cpu_record}

    monkeypatch.setattr(select_mod, "fetch", fake)
    request = select_mod.Request(
        mode=select_mod.FINISHED, starttime="2026-07-15T00:00:00",
        endtime="2026-07-16T00:00:00", user="alice")
    selection = select_mod.sacct_selection(request)
    assert select_mod._fetch_selected(request, selection, ["5"], 12) == {"5": cpu_record}
    assert calls == [(["5"], 12, slurm.epoch(selection.window()[1]), None)]
    assert capsys.readouterr().err == ""


def test_fetch_selected_named_job_supplies_starts(monkeypatch, cpu_record):
    calls = []

    def fake(ids, timeout, bound=None, starts=None):
        calls.append((ids, timeout, bound, starts))
        return {"7": cpu_record}

    monkeypatch.setattr(select_mod, "fetch", fake)
    request = select_mod.Request(mode=select_mod.JOBIDS, jobids=["7"])
    selection = select_mod.sacct_selection(request)
    assert select_mod._fetch_selected(request, selection, ["7"], 12) == {"7": cpu_record}
    assert calls == [(["7"], 12, None, {})]


def test_collect_keeps_the_pending_run_of_a_requeued_job(metric_output):
    metric_output([
        row(JobID="7", Start=OLD, TotalCPU="00:10:00", CPUTime="01:00:00"),
        row(JobID="7.0", TRESUsageInTot="mem=1K"),
        row(JobID="7", Start="Unknown", TotalCPU="00:00:00"),
    ])
    got = em.collect(["7"], None, starts={"7": None})
    assert got["7"].total_cpu_s != 600
    assert got["7"].used_mem_bytes is None
