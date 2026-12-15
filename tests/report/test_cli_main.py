import sys

import pytest

from sgpu.report import cli, collect
from tests.destinations import locked_directory


def _series(jobid, node, metrics=("GPU%",)):
    return [collect.Series(jobid=jobid, node=node, gpu="0", model="H100", metric=metric,
                           stamps=[1000, 1060, 1120], values=[10.0, 20.0, 30.0])
            for metric in metrics]


def _measurement(series=(), averaged_text="", averaged_jobs=0, stats_text=""):
    return collect.Measurement(
        averaged_text=averaged_text, averaged_jobs=averaged_jobs, series=list(series),
        stats_text=stats_text, palette=(), context=[("Source", "live endpoint")],
        source_note="live endpoint", store_note="", slice_note="every sample collected",
        fetched_at=1_785_542_400)


class _Measured:
    def __init__(self):
        self.answer = _measurement()
        self.asked = []


@pytest.fixture
def measured(monkeypatch):
    """The measurement layer, answering every selection with the measurement the test sets."""
    state = _Measured()

    def measure(selection, config_path=None):
        state.asked.append(selection)
        return state.answer

    monkeypatch.setattr(collect, "measure", measure)
    return state


AVERAGED = "JOBID  USER  GPU%\n12345  alice  88\n"


def test_one_job_is_written_to_a_page_named_after_it(tmp_path, monkeypatch, measured, capsys):
    monkeypatch.chdir(tmp_path)
    measured.answer = _measurement(averaged_text=AVERAGED, averaged_jobs=1)
    assert cli.main(["-j", "12345", "--data", "averaged", "--show", "table"]) == 0
    page = (tmp_path / "12345.html").read_text()
    assert "<title>sgpu report: 12345</title>" in page
    assert "12345  alice  88" in page
    assert "Source: live endpoint" in page
    err = capsys.readouterr().err
    assert "sgpu report: measuring 12345 ..." in err
    assert "sgpu report: wrote 12345.html" in err


def test_a_dash_writes_the_page_to_stdout_and_no_file(tmp_path, monkeypatch, measured, capsys):
    monkeypatch.chdir(tmp_path)
    measured.answer = _measurement(averaged_text=AVERAGED, averaged_jobs=1)
    assert cli.main(["-j", "12345", "--data", "averaged", "--show", "table", "-o", "-"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("<!doctype html>")
    assert out.rstrip().endswith("</html>")
    assert list(tmp_path.iterdir()) == []


def test_a_title_given_on_the_command_line_heads_the_page(tmp_path, measured, capsys):
    out = tmp_path / "run.html"
    assert cli.main(["-j", "1", "--data", "averaged", "--title", "Run <7>", "-o", str(out)]) == 0
    page = out.read_text()
    assert "<title>Run &lt;7&gt;</title>" in page
    assert "<h1>Run &lt;7&gt;</h1>" in page


def test_a_selection_without_job_ids_is_titled_after_what_it_selects(tmp_path, monkeypatch,
                                                                    measured, capsys):
    monkeypatch.chdir(tmp_path)
    code = cli.main(["finished", "-p", "kempner_h100", "-u", "alice", "-D", "1"])
    assert code == 0
    page = (tmp_path / "kempner_h100_alice_finished.html").read_text()
    assert "<title>sgpu report: kempner_h100 alice finished</title>" in page
    err = capsys.readouterr().err
    assert "note: --data full draws one job's series" in err
    assert "measuring finished ..." in err
    assert measured.asked[0].data == "averaged"


def test_an_unknown_current_user_is_refused_rather_than_reporting_everybody(monkeypatch,
                                                                           measured, capsys):
    monkeypatch.setattr("sgpu.scope.slurm.default_user", lambda: None)
    assert cli.main(["finished", "-D", "1"]) == 2
    err = capsys.readouterr().err
    assert "could not determine the current user" in err
    assert "--all-users" in err
    assert measured.asked == []


def test_a_bad_axis_value_is_an_error_line_not_a_traceback(measured, capsys):
    assert cli.main(["-j", "1", "--show", "chart"]) == 2
    err = capsys.readouterr().err
    assert "sgpu report: error: --show must be one of table, plot, both" in err
    assert "Traceback" not in err


def test_an_array_job_draws_the_series_of_one_task_and_says_so(tmp_path, measured, capsys):
    pytest.importorskip("bokeh")
    measured.answer = _measurement(series=_series("7_1", "nodeA") + _series("7_2", "nodeB"),
                                   stats_text="Per GPU\n")
    out = tmp_path / "array.html"
    assert cli.main(["-j", "7", "--no-grid", "-o", str(out)]) == 0
    page = out.read_text()
    note = "Series panels cover job 7_1 alone, of the 2 this selection turned out to hold"
    assert note in capsys.readouterr().err
    assert note in page
    assert "nodeA" in page and "nodeB" not in page


def test_one_jobs_series_is_drawn_without_an_array_note(tmp_path, measured, capsys):
    pytest.importorskip("bokeh")
    measured.answer = _measurement(series=_series("7", "nodeA", metrics=("GPU%", "POWER_W")))
    out = tmp_path / "one.html"
    assert cli.main(["-j", "7", "--no-grid", "-o", str(out)]) == 0
    page = out.read_text()
    assert "nodeA" in page
    assert "Series panels cover" not in page
    assert "Series panels cover" not in capsys.readouterr().err


def test_series_without_bokeh_name_the_extra_and_query_nothing(tmp_path, monkeypatch, measured,
                                                               capsys):
    monkeypatch.setitem(sys.modules, "bokeh", None)
    measured.answer = _measurement(series=_series("7", "nodeA"))
    out = tmp_path / "plot.html"
    code = cli.main(["-j", "7", "--data", "series", "--show", "plot", "-o", str(out)])
    err = capsys.readouterr().err
    assert code == 2
    assert "plotting needs bokeh" in err and "Traceback" not in err
    assert not out.exists()
    assert measured.asked == [], "the jobs were measured for a page that cannot be drawn"


def test_an_averaged_table_needs_no_bokeh(tmp_path, monkeypatch, measured, capsys):
    monkeypatch.setitem(sys.modules, "bokeh", None)
    measured.answer = _measurement(averaged_text=AVERAGED, averaged_jobs=1)
    out = tmp_path / "table.html"
    assert cli.main(["-j", "12345", "--data", "averaged", "--show", "table",
                     "-o", str(out)]) == 0
    page = out.read_text()
    assert "<h2>Time-averaged</h2>" in page
    assert "12345  alice  88" in page


def test_a_table_of_one_jobs_series_needs_no_plotting_library(tmp_path, monkeypatch, measured,
                                                               capsys):
    monkeypatch.setitem(sys.modules, "bokeh", None)
    measured.answer = _measurement(averaged_text=AVERAGED, averaged_jobs=1)
    out = tmp_path / "page.html"
    assert cli.main(["-j", "12345", "--show", "table", "-o", str(out)]) == 0
    assert out.exists() and measured.asked


def test_plots_of_series_without_the_plotting_library_are_refused_before_measuring(
        monkeypatch, measured, capsys):
    monkeypatch.setitem(sys.modules, "bokeh", None)
    assert cli.main(["-j", "12345", "--show", "plot"]) == 2
    assert "bokeh" in capsys.readouterr().err and measured.asked == []


def test_a_runtime_floor_reaches_the_measurement_in_seconds():
    from sgpu.report import collect, settings
    from sgpu.scope import config as jconfig

    selection = settings.Selection(mode="finished", explicit_mode=True, jobids=(),
                                   user="alice", all_users=False, account=None,
                                   partition="gpu", days=1, lastn=None, starttime=None,
                                   endtime=None, state=None, min_elapsed="30m",
                                   no_store=False, requery_empty=False, data="averaged",
                                   show="table", all_metrics=False, ts=False, step=None,
                                   out=None, title=None, grid=True, timeout=None, workers=8)
    request = collect._request(selection, jconfig.Config(
        prometheus_url=None, sampling_period=60, sampling_period_explicit=False,
        site_prom_config_path=None, thresholds=jconfig.Thresholds(),
        defaults=jconfig.Defaults(workers=8, timeout=60.0)))
    assert request.min_elapsed == 1800


@pytest.mark.parametrize("flag,value,said", [
    ("-N", "0", "-N/--lastn must be a positive integer"),
    ("-N", "-3", "-N/--lastn must be a positive integer"),
    ("-D", "0", "-D/--days must be a positive integer"),
    ("-D", "-2", "-D/--days must be a positive integer"),
])
def test_a_window_count_below_one_is_refused_before_anything_is_measured(measured, capsys,
                                                                        flag, value, said):
    argv = ["finished", "-u", "alice", flag, value, "--data", "averaged", "--show", "table"]
    assert cli.main(argv) == 2
    assert "sgpu report: error: %s" % said in capsys.readouterr().err
    assert measured.asked == []


@pytest.mark.parametrize("argv", (["-j", "7", "--step=-60", "--show", "table"],
                                  ["running", "-u", "alice", "--step=-1"],
                                  ["finished", "-u", "alice", "-N", "2", "--step=-60"]))
def test_a_negative_step_is_refused_before_anything_is_measured(measured, capsys, argv):
    assert cli.main(argv) == 2
    assert ("sgpu report: error: --step cannot be negative; 0, like leaving it out, lets sgpu "
            "scope choose the step") in capsys.readouterr().err
    assert measured.asked == []


def test_a_step_of_zero_is_measured_as_the_automatic_step(measured):
    assert cli.main(["-j", "7", "--step", "0", "--show", "table", "-o", "-"]) == 0
    assert [selection.step for selection in measured.asked] == [0]


def test_the_step_help_gives_its_default_and_range(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    said = " ".join(capsys.readouterr().out.split())
    assert ("--step SECONDS sample the series at this step, 0 or more (default and 0: the "
            "scrape interval, widened on a long job to stay under Prometheus' point cap)"
            in said)


def test_a_window_count_of_one_is_measured(measured):
    assert cli.main(["finished", "-u", "alice", "-N", "1", "-o", "-"]) == 0
    assert [selection.lastn for selection in measured.asked] == [1]


@pytest.mark.parametrize("body,expect", [
    ("eff = false\n", "[eff] must be a table, not False"),
    ("[thresholds]\nsummary = []\n", "[thresholds.summary] must be a table of edge names"),
])
def test_a_scope_table_written_as_a_value_stops_the_report_before_it_measures(
        tmp_path, monkeypatch, capsys, body, expect):
    path = tmp_path / "scope.toml"
    path.write_text(body)
    monkeypatch.setenv("SGPU_SCOPE_CONFIG", str(path))
    assert cli.main(["-j", "12345", "--data", "averaged", "--show", "table", "-o", "-"]) == 2
    said = capsys.readouterr()
    assert "sgpu report: error: %s" % expect in said.err
    assert said.out == ""


@pytest.mark.parametrize("case", ["a directory", "a missing directory", "a locked directory"])
def test_a_page_that_cannot_be_written_is_refused_before_anything_is_measured(
        tmp_path, measured, capsys, case):
    if case == "a directory":
        out, why = tmp_path, "it is a directory"
    elif case == "a missing directory":
        out = tmp_path / "absent" / "run.html"
        why = "the directory %s does not exist" % out.parent
    else:
        out = locked_directory(tmp_path) / "run.html"
        why = "the directory %s is not writable by you" % out.parent
    assert cli.main(["-j", "12345", "--data", "averaged", "--show", "table",
                     "-o", str(out)]) == 2
    err = capsys.readouterr().err
    assert ("sgpu report: error: cannot write the page to %s: %s. Nothing was measured; name "
            "another file with -o, or '-o -' for stdout" % (out, why)) in err
    assert "Traceback" not in err
    assert measured.asked == []


def test_a_page_that_cannot_be_written_after_measuring_is_an_error_not_a_traceback(
        tmp_path, monkeypatch, capsys):
    out = tmp_path / "run.html"

    def measure(selection, config_path=None):
        out.mkdir()
        return _measurement(averaged_text=AVERAGED, averaged_jobs=1)

    monkeypatch.setattr(collect, "measure", measure)
    assert cli.main(["-j", "12345", "--data", "averaged", "--show", "table",
                     "-o", str(out)]) == 2
    err = capsys.readouterr().err
    assert "sgpu report: error: cannot write the page to %s: Is a directory" % out in err
    assert "wrote" not in err
