import io
import sys
import warnings

import pytest

from sgpu.scope import config as config_module
from sgpu.scope import plot
from sgpu.scope.errors import ScopeError
from sgpu.scope.report import _ESC_RE
from tests.extras import needs_plotext

pytestmark = needs_plotext

SUMMARY = "JOBID,GPU%,SM_ACT%,POWER_W\n100,50,-,250\n"

TWO_NODES = ("JOBID,EPOCH,TIME,NODE,GPU,GPU%,SM_ACT%\n"
             "100,1000,t0,node01,0,90,50\n"
             "100,1060,t1,node01,0,92,52\n"
             "100,1000,t0,node02,0,80,40\n"
             "100,1060,t1,node02,0,82,42\n")

TWO_GPUS = ("JOBID,EPOCH,TIME,NODE,GPU,GPU%,SM_ACT%\n"
            "100,1000,t0,node01,0,90,50\n"
            "100,1060,t1,node01,0,92,-\n"
            "100,-,t2,node01,0,99,99\n"
            "100,1000,t0,node01,1,80,-\n"
            "100,1060,t1,node01,1,82,-\n")


class _Terminal(io.StringIO):
    def isatty(self):
        return True


def _csv(tmp_path, text, name="in.csv"):
    path = tmp_path / name
    path.write_text(text)
    return str(path)


def _stats(out):
    return [line.split(" min ")[0].split() for line in out.splitlines()
            if " min " in line and " last " in line and not line.lstrip().startswith("-")]


def test_missing_plotting_libraries_name_the_package_and_the_fix(monkeypatch):
    monkeypatch.setitem(sys.modules, "plotext", None)
    with pytest.raises(ScopeError) as exc:
        plot.load_libs()
    assert "missing: plotext" in str(exc.value)
    assert "pip install plotext rich" in str(exc.value)


def test_blank_lines_are_ignored_and_short_rows_are_padded():
    columns, rows = plot.parse_csv(io.StringIO("\nJOBID,GPU%,POWER_W\n\n100,50,250\n101\n\n"))
    assert columns == ["JOBID", "GPU%", "POWER_W"]
    assert rows == [{"JOBID": "100", "GPU%": "50", "POWER_W": "250"},
                    {"JOBID": "101", "GPU%": "", "POWER_W": ""}]


def test_a_csv_named_by_path_is_closed_before_the_plot_returns(tmp_path, capsys):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always", ResourceWarning)
        plot.run(plot.default_args(file=_csv(tmp_path, SUMMARY), no_color=True))
    assert "utilization" in capsys.readouterr().out
    assert [str(w.message) for w in seen if issubclass(w.category, ResourceWarning)] == []


def test_bars_skip_a_column_without_values_and_print_watts_as_a_number(tmp_path, capsys):
    plot.run(plot.default_args(file=_csv(tmp_path, SUMMARY), no_color=True))
    out = capsys.readouterr().out
    assert "utilization  100" in out
    assert "SM_ACT%" not in out
    assert "  POWER_W  250\n" in out
    assert " 50.0%" in out


def test_no_color_in_the_environment_turns_color_off(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("NO_COLOR", "1")
    args = plot.default_args(file=_csv(tmp_path, SUMMARY))
    plot.run(args)
    assert args.no_color is True
    assert "utilization  100" in capsys.readouterr().out


def test_with_no_file_and_a_terminal_on_stdin_plot_asks_for_input(monkeypatch):
    monkeypatch.setattr(sys, "stdin", _Terminal(""))
    with pytest.raises(ScopeError) as exc:
        plot.run(plot.default_args())
    assert "no input: pipe 'sgpu scope <view> --csv' in, or pass a CSV file." in str(exc.value)


def test_a_csv_piped_on_stdin_is_plotted(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO(SUMMARY))
    plot.run(plot.default_args(no_color=True))
    assert "  POWER_W  250\n" in capsys.readouterr().out


def test_a_header_with_no_rows_is_an_empty_selection(tmp_path):
    with pytest.raises(ScopeError) as exc:
        plot.run(plot.default_args(file=_csv(tmp_path, "JOBID,GPU%\nMean,50\n")))
    assert "no data rows in the CSV (empty selection?)." in str(exc.value)


def test_a_single_job_histogram_falls_back_to_bars(tmp_path, capsys):
    plot.run(plot.default_args(file=_csv(tmp_path, SUMMARY), kind="hist", no_color=True))
    captured = capsys.readouterr()
    assert "histogram needs multiple jobs; showing bars instead" in captured.err
    assert "  POWER_W  250\n" in captured.out


def test_a_histogram_needs_a_percentage_column(tmp_path):
    with pytest.raises(ScopeError) as exc:
        plot.run(plot.default_args(file=_csv(tmp_path, "JOBID,POWER_W\n1,100\n2,200\n"),
                                   kind="hist"))
    assert str(exc.value) == "no percentage metric column to histogram (try --metric)"


def test_a_histogram_of_a_column_the_csv_lacks_lists_the_ones_it_has(tmp_path):
    path = _csv(tmp_path, "JOBID,STATE,GPU%,POWER_W\n1,COMPLETED,10,100\n2,COMPLETED,20,200\n")
    with pytest.raises(ScopeError) as exc:
        plot.run(plot.default_args(file=path, kind="hist", metric="TENSOR%"))
    assert "metric 'TENSOR%' not in CSV columns: GPU%, POWER_W" in str(exc.value)


def test_a_histogram_of_a_column_without_numbers_is_refused(tmp_path):
    with pytest.raises(ScopeError) as exc:
        plot.run(plot.default_args(file=_csv(tmp_path, "JOBID,GPU%\n1,-\n2,-\n"),
                                   kind="hist"))
    assert "no numeric values for GPU%" in str(exc.value)


def test_a_histogram_honors_an_explicit_size(tmp_path, capsys):
    path = _csv(tmp_path, "JOBID,GPU%\n" + "".join("%d,%d\n" % (i, 10 * i) for i in range(6)))
    plot.run(plot.default_args(file=path, kind="hist", width=60, height=14, no_color=True))
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 14
    assert max(len(_ESC_RE.sub("", line)) for line in lines) <= 60


def test_a_line_chart_needs_a_time_series(tmp_path):
    with pytest.raises(ScopeError) as exc:
        plot.run(plot.default_args(file=_csv(tmp_path, SUMMARY), kind="line"))
    assert "--kind line needs a time series" in str(exc.value)


def test_a_line_chart_of_metrics_the_csv_lacks_is_refused(tmp_path):
    with pytest.raises(ScopeError) as exc:
        plot.run(plot.default_args(file=_csv(tmp_path, TWO_NODES), metric="TENSOR%,DRAM%"))
    assert "none of --metric in CSV" in str(exc.value)


def test_a_time_series_without_a_single_timestamp_is_refused(tmp_path):
    path = _csv(tmp_path, "JOBID,EPOCH,TIME,NODE,GPU,SM_ACT%\n100,-,t0,node01,0,50\n")
    with pytest.raises(ScopeError) as exc:
        plot.run(plot.default_args(file=path))
    assert "no timestamped samples" in str(exc.value)


def test_several_nodes_chart_one_metric_per_node_and_say_so(tmp_path, capsys):
    plot.run(plot.default_args(file=_csv(tmp_path, TWO_NODES), no_color=True, width=80))
    captured = capsys.readouterr()
    assert "multi-node view charts one metric (GPU%)" in captured.err
    assert "node01  GPU%" in captured.out and "node02  GPU%" in captured.out
    assert _stats(captured.out) == [["node01", "gpu0", "GPU%"], ["node02", "gpu0", "GPU%"]]


def test_one_named_metric_across_several_nodes_needs_no_note(tmp_path, capsys):
    plot.run(plot.default_args(file=_csv(tmp_path, TWO_NODES), metric="SM_ACT%",
                               no_color=True, width=80))
    captured = capsys.readouterr()
    assert "multi-node" not in captured.err
    assert "node01  SM_ACT%" in captured.out and "node02  SM_ACT%" in captured.out


def test_a_named_node_narrows_the_chart_to_its_own_gpus(tmp_path, capsys):
    plot.run(plot.default_args(file=_csv(tmp_path, TWO_NODES), node="node02", no_color=True,
                               width=80))
    captured = capsys.readouterr()
    assert "multi-node" not in captured.err
    assert "node01" not in captured.out
    assert _stats(captured.out) == [["GPU%"], ["SM_ACT%"]]


def test_a_node_the_csv_does_not_hold_lists_the_ones_it_does(tmp_path):
    with pytest.raises(ScopeError) as exc:
        plot.run(plot.default_args(file=_csv(tmp_path, TWO_NODES), node="node09"))
    assert "no rows for node 'node09'. Available: node01, node02" in str(exc.value)


def test_node_and_gpu_filters_are_ignored_for_a_csv_without_those_columns(tmp_path, capsys):
    plot.run(plot.default_args(file=_csv(tmp_path, SUMMARY), node="node01", gpuid="0",
                               no_color=True))
    err = capsys.readouterr().err
    assert "--node ignored (no NODE column in this CSV)" in err
    assert "--gpu ignored (no GPU column in this CSV)" in err


def test_per_metric_charts_draw_one_line_per_gpu_and_skip_gaps(tmp_path, capsys):
    plot.run(plot.default_args(file=_csv(tmp_path, TWO_GPUS), by="metric", no_color=True,
                               width=80))
    out = capsys.readouterr().out
    assert _stats(out) == [["node01", "gpu0", "GPU%"], ["node01", "gpu0", "SM_ACT%"],
                           ["node01", "gpu1", "GPU%"]]
    gpu0_smact = next(line for line in out.splitlines()
                      if "gpu0" in line and "SM_ACT%" in line and " min " in line)
    assert "min   50.0" in gpu0_smact and "last   50.0" in gpu0_smact


@pytest.mark.parametrize("gap", ["", "nan"], ids=["blank", "invalid"])
def test_a_blank_or_an_invalid_cell_is_a_gap_in_the_chart(tmp_path, capsys, gap):
    text = TWO_GPUS.replace(",-\n", ",%s\n" % gap)
    plot.run(plot.default_args(file=_csv(tmp_path, text), by="metric", no_color=True,
                               width=80))
    assert _stats(capsys.readouterr().out) == [["node01", "gpu0", "GPU%"],
                                               ["node01", "gpu0", "SM_ACT%"],
                                               ["node01", "gpu1", "GPU%"]]


MIXED_IDS = ("JOBID,EPOCH,TIME,NODE,GPU,GPU%\n"
             "100,1000,t0,node01,10,70\n"
             "100,1060,t1,node01,10,72\n"
             "100,1000,t0,node01,0.1,40\n"
             "100,1060,t1,node01,0.1,42\n"
             "100,1000,t0,node01,2,60\n"
             "100,1060,t1,node01,2,62\n"
             "100,1000,t0,node01,0,90\n"
             "100,1060,t1,node01,0,92\n")


def test_whole_cards_and_mig_slices_are_charted_together_in_number_order(tmp_path, capsys):
    plot.run(plot.default_args(file=_csv(tmp_path, MIXED_IDS), no_color=True, width=80))
    assert _stats(capsys.readouterr().out) == [
        ["node01", "gpu%s" % gpu, "GPU%"] for gpu in ("0", "0.1", "2", "10")]


def test_mixed_gpu_ids_across_nodes_chart_each_node_in_number_order(tmp_path, capsys):
    text = MIXED_IDS + "100,1000,t0,node02,1,30\n100,1060,t1,node02,1,32\n"
    plot.run(plot.default_args(file=_csv(tmp_path, text), no_color=True, width=80))
    captured = capsys.readouterr()
    assert "node01  GPU%" in captured.out and "node02  GPU%" in captured.out
    assert _stats(captured.out) == [
        ["node01", "gpu%s" % gpu, "GPU%"] for gpu in ("0", "0.1", "2", "10")] + [
        ["node02", "gpu1", "GPU%"]]


def test_the_compact_view_leaves_out_a_series_without_samples(tmp_path, capsys):
    plot.run(plot.default_args(file=_csv(tmp_path, TWO_GPUS), compact=True, no_color=True,
                               width=80))
    out = capsys.readouterr().out
    sparks = [line.split("┤")[0].split() for line in out.splitlines() if "┤" in line]
    assert sparks == [["node01", "gpu0", "GPU%"], ["node01", "gpu0", "SM_ACT%"],
                      ["node01", "gpu1", "GPU%"]]


def test_the_compact_view_draws_a_dash_for_a_span_that_overflows(tmp_path, capsys):
    text = ("JOBID,EPOCH,TIME,NODE,GPU,GPU%\n"
            "100,1000,t0,node01,0,1e308\n"
            "100,1060,t1,node01,0,-1e308\n")
    plot.run(plot.default_args(file=_csv(tmp_path, text), compact=True, no_color=True,
                               width=80))
    sparks = [line.split("┤") for line in capsys.readouterr().out.splitlines() if "┤" in line]
    assert [(head.split(), tail) for head, tail in sparks] == [(["GPU%"], "-")]


UNSCALABLE = ("JOBID,EPOCH,TIME,NODE,GPU,GPU%\n"
              "100,1000,t0,node01,0,1.7e308\n"
              "100,1060,t1,node01,0,-1.7e308\n"
              "100,1000,t0,node01,1,NaN\n"
              "100,1060,t1,node01,1,inf\n"
              "100,1000,t0,node01,2,40\n"
              "100,1060,t1,node01,2,60\n")


def test_a_series_too_large_to_plot_is_left_out_with_a_note(tmp_path, capsys):
    plot.run(plot.default_args(file=_csv(tmp_path, UNSCALABLE), no_color=True, width=80))
    captured = capsys.readouterr()
    assert [line for line in captured.err.splitlines() if "too large" in line] == [
        "note: gpu0 is left out of the plot: its values are too large to draw"]
    drawn = captured.out.split("min / mean / max / last")[0]
    assert "gpu2" in drawn and "gpu0" not in drawn and "gpu1" not in drawn, drawn


@pytest.mark.parametrize("epoch", ["1" + "0" * 400, "-1", "100000000000000000000", "1.7e308"])
def test_a_time_the_platform_cannot_show_is_no_sample_time(tmp_path, epoch):
    text = "JOBID,EPOCH,TIME,NODE,GPU,GPU%\n" + "100,%s,t0,node01,0,40\n" % epoch
    with pytest.raises(ScopeError, match="no timestamped samples"):
        plot.run(plot.default_args(file=_csv(tmp_path, text), no_color=True, width=80))


def test_more_metrics_than_panels_are_capped_with_a_note(tmp_path, capsys):
    path = tmp_path / "c.toml"
    path.write_text("[plot]\npanels = 1\n")
    config_module.set_config(config_module.load_config(str(path)))
    plot.run(plot.default_args(file=_csv(tmp_path, TWO_GPUS), by="metric", no_color=True,
                               width=80))
    captured = capsys.readouterr()
    assert "showing 1 of 2 metrics; narrow with --metric/--node/--gpu" in captured.err
    assert "SM_ACT%" not in captured.out.split("min / mean")[0]
