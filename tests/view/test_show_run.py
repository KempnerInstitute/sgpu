import subprocess
import sys
import time

import pytest

from sgpu.view import show
from sgpu.view import tree as jtree

from .conftest import FIXTURES

FIXTURE = FIXTURES / "ts_sample.csv"

HEADER = "JOBID,USER,EPOCH,TIME,NODE,GPU,MODEL,GPU%\n"


class _Scope:
    def __init__(self):
        self.csv = ""
        self.fails = None
        self.requests = []


@pytest.fixture
def scope(monkeypatch):
    """scope's series query, answering with the CSV the test sets."""
    state = _Scope()

    def emit_timeseries(request, cfg, timeout, workers, specs, step, options, out=None,
                        failed=None):
        state.requests.append(request)
        if state.fails is not None:
            raise state.fails
        out.write(state.csv)
        return {}

    monkeypatch.setattr("sgpu.scope.select.emit_timeseries", emit_timeseries)
    monkeypatch.setenv("USER", "someone")
    return state


def test_an_outline_lists_the_first_samples_of_a_gpu_and_counts_the_rest(tmp_path, capsys):
    capture = tmp_path / "busy.csv"
    capture.write_text(HEADER + "".join(
        "7,alice,%d,2026-08-19T14:2%d:00,n1,0,H100,%d\n" % (1787163600 + 60 * i, i, 10 * i)
        for i in range(5)))
    assert show.main(["--outline", "--from", str(capture)]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0].startswith("alice  (1 jobs")
    assert "        ... 2 more samples" in out.splitlines()


def test_an_outline_names_under_its_job_a_query_that_failed(capsys):
    columns = ["JOBID", "USER", "EPOCH", "TIME", "NODE", "GPU", "GPU%", "SM_ACT%"]
    rows = [dict(zip(columns, ["7", "alice", "1000", "", "n1", "0", "0.0", ""]))]
    why = "the SM_ACT% range query failed: query timed out"
    show._outline(jtree.build(columns, rows), failed={"7": {"SM_ACT%": why}})
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].startswith("  7  (1 nodes, 1 GPUs)")
    assert lines[2] == "    unknown, not absent: %s" % why


def test_a_summary_of_a_capture_names_the_file_and_its_jobs(capsys):
    assert show.main(["--summary", "--from", str(FIXTURE)]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "file %s" % FIXTURE
    assert "36822372" in out


def _summary_bar(tmp_path, monkeypatch, capsys, cells_by_job):
    capture = tmp_path / "nonfinite.csv"
    capture.write_text(HEADER + "".join(
        "%s,alice,%d,,n1,0,H100,%s\n" % (jobid, 1787163600 + 60 * index, cell)
        for jobid, cells in cells_by_job.items() for index, cell in enumerate(cells)))
    monkeypatch.setenv("COLUMNS", "80")
    assert show.main(["--summary", "--from", str(capture)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[2] == "utilization (mean of %d jobs)" % len(cells_by_job)
    return out[4].split()


def test_a_summary_of_a_capture_leaves_nonfinite_readings_out_of_the_mean(tmp_path, monkeypatch,
                                                                         capsys):
    bar = _summary_bar(tmp_path, monkeypatch, capsys,
                       {"7": ["inf", "40", "+Infinity", "80"], "8": ["inf"]})
    assert bar[0] == "GPU%" and bar[-1] == "60.0%"


def test_a_summary_of_a_capture_with_only_nonfinite_readings_shows_a_dash(tmp_path, monkeypatch,
                                                                          capsys):
    bar = _summary_bar(tmp_path, monkeypatch, capsys, {"7": ["NaN", "inf"], "8": ["-inf"]})
    assert bar == ["GPU%", "-"]


UNSHOWABLE = ["1" + "0" * 400, "-1", "100000000000000000000"]

SHOWABLE = 1787163600


def _unshowable_capture(tmp_path, epoch):
    capture = tmp_path / "unshowable.csv"
    capture.write_text(HEADER + "7,alice,%s,,n1,0,H100,40\n" % epoch
                       + "7,alice,%d,,n1,0,H100,60\n" % SHOWABLE)
    return capture


@pytest.mark.parametrize("epoch", UNSHOWABLE, ids=["400-digits", "negative", "1e20"])
def test_an_epoch_the_platform_cannot_show_is_an_unknown_time_in_the_outline(tmp_path, capsys,
                                                                             epoch):
    assert show.main(["--outline", "--from", str(_unshowable_capture(tmp_path, epoch))]) == 0
    assert capsys.readouterr().out.splitlines()[-2:] == ["        %d" % SHOWABLE, "        ?"]


@pytest.mark.parametrize("epoch", UNSHOWABLE, ids=["400-digits", "negative", "1e20"])
def test_an_epoch_the_platform_cannot_show_reaches_no_pane_of_the_terminal_view(tmp_path,
                                                                                monkeypatch,
                                                                                epoch):
    pytest.importorskip("textual", reason="needs textual")
    from sgpu.view import app, stats

    opened = {}
    monkeypatch.setattr("sgpu.view.tui.launch",
                        lambda tree, **kwargs: opened.update(kwargs, tree=tree) or 0)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    assert show.main(["--from", str(_unshowable_capture(tmp_path, epoch))]) == 0
    built = opened["tree"]
    job = built.users[0].jobs[0]
    gpu = job.hosts[0].gpus[0]
    assert [sample.epoch for sample in gpu.gpu_samples] == [SHOWABLE, None]
    assert opened["verdicts"] is not None and opened["verdicts"].label_for("7")
    sampled = "SAMPLED %s" % stats.format_window((SHOWABLE, SHOWABLE))
    for node in (built, built.users[0], job, job.hosts[0], gpu):
        pane = "\n".join(app.detail_lines(node, built.metrics))
        assert sampled in pane, pane
    assert app.detail_lines(gpu.gpu_samples[1], built.metrics)[2:4] == [
        "%-12s %s" % ("EPOCH", "-"), "%-12s %s" % ("TIME", "-")]


def test_a_summary_of_an_empty_capture_says_nothing_matched(tmp_path, capsys):
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    assert show.main(["--summary", "--from", str(empty)]) == 0
    assert capsys.readouterr().out.strip() == "(nothing matched file %s)" % empty


def test_a_layer_that_cannot_answer_stops_show_before_any_fetch(monkeypatch, capsys):
    monkeypatch.delattr("sgpu.scope.select.emit_timeseries")
    assert show.main(["-j", "7"]) == 1
    err = capsys.readouterr().err
    assert "sgpu view: this sgpu scope cannot answer:" in err
    assert "sgpu.scope.select has no emit_timeseries" in err
    assert "sgpu view preflight" in err
    assert "fetching" not in err


def test_a_failed_fetch_is_one_line_not_a_traceback(scope, capsys):
    from sgpu.scope.errors import ScopeError
    scope.fails = ScopeError("prometheus unreachable")
    assert show.main(["-j", "7"]) == 1
    err = capsys.readouterr().err
    assert "sgpu view: fetch failed: ScopeError: prometheus unreachable" in err
    assert "Traceback" not in err


def test_nothing_found_for_named_jobs_does_not_suggest_running_ones(scope, capsys):
    assert show.main(["-j", "7"]) == 0
    err = capsys.readouterr().err
    assert "sgpu view: nothing matched jobs 7" in err
    assert "No running jobs of yours" not in err


def test_on_a_terminal_the_tree_opens_with_its_verdicts_colors_and_a_refetch(scope, monkeypatch,
                                                                            capsys):
    scope.csv = "".join(line for line in FIXTURE.read_text().splitlines(True)
                        if line.split(",")[0] in ("JOBID", "36822372"))
    squeue = []

    def run(cmd, **_options):
        squeue.append(cmd)
        assert cmd[0] == "squeue"
        return subprocess.CompletedProcess(cmd, 0, stdout="36822372|1:00:00|kempner_h100\n",
                                           stderr="")

    opened = {}

    def launch(tree, **kwargs):
        opened.update(kwargs, tree=tree, again=kwargs["refetch"]())
        return 0

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr("sgpu.view.tui.launch", launch)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)

    assert show.main(["-j", "36822372"]) == 0
    assert [user.user for user in opened["tree"].users] == ["bala"]
    assert opened["fetch"].selection == "jobs 36822372"
    assert opened["elapsed"] == {"36822372": {"elapsed": "1:00:00",
                                              "partition": "kempner_h100"}}
    assert opened["verdicts"].label_for("36822372")
    assert opened["colors"] is not None
    assert opened["reclassify"](opened["again"]).labels == opened["verdicts"].labels
    assert opened["again"].rows == opened["fetch"].rows
    assert [r.jobids for r in scope.requests] == [["36822372"], ["36822372"]]
    assert squeue and squeue[0][squeue[0].index("-j") + 1] == "36822372"


def test_a_view_file_and_the_scope_file_each_keep_their_own_settings(tmp_path, monkeypatch):
    from sgpu import cli as root
    scope_file = tmp_path / "scope.toml"
    scope_file.write_text('[defaults]\nstate = "failed"\ndays = 4\n')
    view_file = tmp_path / "view.toml"
    view_file.write_text('[view]\nwindow = "2h"\n[select]\nuser = "carol"\n')
    monkeypatch.setenv("SGPU_SCOPE_CONFIG", str(scope_file))
    seen = []

    def emit_timeseries(request, cfg, timeout, workers, specs, step, options, out=None,
                        failed=None):
        seen.append((request, cfg, options))
        return {}

    monkeypatch.setattr("sgpu.scope.select.emit_timeseries", emit_timeseries)
    assert root.main(["view", "finished", "-c", str(view_file), "--outline"]) == 0
    [(request, cfg, options)] = seen
    assert (request.state, request.days, cfg.defaults.days) == ("failed", 4, 4)
    assert (request.user, options.window) == ("carol", 7200)


@pytest.mark.parametrize("scope_body,expect", [
    ('[defaults]\nstate = "failed"\ndayz = 4\n', "[defaults] does not take 'dayz'"),
    ('[defaults]\nstate = "failed"\n[select]\nuser = "carol"\n',
     "sgpu scope reads no table [select];"),
])
def test_the_view_refuses_a_scope_file_with_a_misspelled_key_before_it_measures(
        tmp_path, monkeypatch, capsys, scope_body, expect):
    from sgpu import cli as root
    scope_file = tmp_path / "scope.toml"
    scope_file.write_text(scope_body)
    view_file = tmp_path / "view.toml"
    view_file.write_text('[view]\nwindow = "2h"\n')
    monkeypatch.setenv("SGPU_SCOPE_CONFIG", str(scope_file))
    seen = []
    monkeypatch.setattr("sgpu.scope.select.emit_timeseries",
                        lambda *args, **kwargs: seen.append(args) or {})
    assert root.main(["view", "finished", "-c", str(view_file), "--outline"]) != 0
    assert seen == []
    assert expect in capsys.readouterr().err


def test_a_capture_whose_time_cannot_be_read_counts_as_fetched_now(tmp_path):
    before = int(time.time())
    stamp = show._mtime(str(tmp_path / "gone.csv"))
    assert before <= stamp <= int(time.time())
