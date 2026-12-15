import io

import pytest

from sgpu.scope import plot
from sgpu.scope.cli import handle_plot, parse_argv
from sgpu.scope.config import Thresholds
from sgpu.scope.errors import ScopeError
from sgpu.scope.report import _ESC_RE
from tests.extras import needs_plotext

THRESHOLDS = Thresholds()

SUMMARY_CSV = """\
User,alice
Select,x
JOBID,STATE,NODES,GPUS,CPU%,MEM%,GPU%,GMEM%,RUNTIME,NAME
100,COMPLETED,1,2,75,50,70,50,01:00:00,train
"""

HEAT_CSV = """\
User,alice
Select,x
JOBID,STATE,NAME,NODE,GPU,DUR_S,SM_ACT%,OCC%,TENSOR%,DRAM%,POWER_W
100,COMPLETED,train,node01,0,100,80.0,20.0,5.0,10.0,300
100,COMPLETED,train,node01,1,100,40.0,10.0,1.0,5.0,500
"""

LINE_CSV = """\
JOBID,EPOCH,TIME,NODE,GPU,SM_ACT%,OCC%
100,1000,2020-01-01T00:00:00,node01,0,80.0,20.0
100,1060,2020-01-01T00:01:00,node01,0,60.0,15.0
"""


def test_parse_csv_skips_context_and_mean():
    text = SUMMARY_CSV + "Mean,,,,60,40,50,30,,\n"
    columns, rows = plot.parse_csv(io.StringIO(text))
    assert columns[0] == "JOBID"
    assert len(rows) == 1
    assert rows[0]["JOBID"] == "100"


def test_parse_csv_without_header_raises():
    with pytest.raises(ScopeError):
        plot.parse_csv(io.StringIO("no,header,here\n1,2,3\n"))


def test_to_float():
    assert plot.to_float("-") is None
    assert plot.to_float("") is None
    assert plot.to_float("x") is None
    assert plot.to_float("3.5") == 3.5


def test_metric_cols_excludes_ids():
    columns = ["JOBID", "STATE", "CPU%", "GPU%", "POWER_W"]
    assert plot.metric_cols(columns) == ["CPU%", "GPU%", "POWER_W"]


def test_is_pct():
    assert plot.is_pct("GPU%")
    assert not plot.is_pct("POWER_W")


def test_grade_thresholds():
    assert plot.grade("GPU%", 9, THRESHOLDS) == "red"
    assert plot.grade("GPU%", 15, THRESHOLDS) == "yellow"
    assert plot.grade("GPU%", 60, THRESHOLDS) == "green"
    assert plot.grade("SM_ACT%", 9, THRESHOLDS) == "red"
    assert plot.grade("POWER_W", 73, THRESHOLDS) == "red"
    assert plot.grade("POWER_W", 300, THRESHOLDS) == "green"
    assert plot.grade("RUNTIME", 5, THRESHOLDS) == "white"


def test_detect_kind():
    assert plot.detect_kind(["JOBID", "EPOCH", "TIME", "SM_ACT%"]) == "line"
    assert plot.detect_kind(["JOBID", "NODE", "GPU", "DUR_S", "SM_ACT%"]) == "heat"
    assert plot.detect_kind(["JOBID", "NODE", "GPU", "RUNTIME", "GPU%"]) == "heat"
    assert plot.detect_kind(["JOBID", "CPU%"]) == "summary"


def test_braille_spark():
    assert plot.braille_spark([], 5) == ("", None, None)
    spark, lo, hi = plot.braille_spark([1, 2, 3, 4], 4)
    assert (lo, hi) == (1, 4)
    assert len(spark) == 4
    assert all(0x2800 <= ord(ch) <= 0x28FF for ch in spark)


def test_braille_spark_draws_nothing_for_a_span_that_overflows():
    assert plot.braille_spark([1e308, -1e308], 4) == ("", None, None)
    assert plot.braille_spark([1e308, 0.0, -1e308], 4) == ("", None, None)
    nan, inf = float("nan"), float("inf")
    assert plot.braille_spark([inf, 1.0, nan, 2.0, -inf], 4) == plot.braille_spark([1.0, 2.0], 4)
    assert plot.braille_spark([nan, inf, -inf], 4) == ("", None, None)


def _run_plot(tmp_path, name, csv_text, capsys, extra=None):
    path = tmp_path / name
    path.write_text(csv_text)
    argv = ["plot", "-f", str(path), "--no-color"] + (extra or [])
    args = parse_argv(argv)
    handle_plot(args)
    return capsys.readouterr().out


@needs_plotext
def test_render_bars_smoke(tmp_path, capsys):
    out = _run_plot(tmp_path, "s.csv", SUMMARY_CSV, capsys)
    assert "CPU%" in out and "GPU%" in out


@pytest.mark.parametrize("csv_text,name,expected", [
    (LINE_CSV, "l.csv", 8.0),
    (SUMMARY_CSV, "s.csv", 5.0),
])
@needs_plotext
def test_the_band_table_follows_the_csv_not_the_kind_flag(tmp_path, monkeypatch,
                                                          csv_text, name, expected):
    import dataclasses

    from sgpu.scope import config as config_module
    config_module.set_config(dataclasses.replace(
        config_module.get_config(),
        thresholds=Thresholds(by_metric={"CPU%": {"wasteful": 5.0}}),
        timeslice_thresholds=Thresholds(by_metric={"CPU%": {"wasteful": 8.0}})))
    seen = {}
    monkeypatch.setattr(plot, "render_bars",
                        lambda cols, rows, args, _c, _t, thr, pal=None:
                        seen.setdefault("t", thr))
    path = tmp_path / name
    path.write_text(csv_text)
    args = parse_argv(
        ["plot", "-f", str(path), "--no-color", "--kind", "bars"])
    handle_plot(args)
    assert seen["t"].edge("wasteful", "CPU%") == expected


@needs_plotext
def test_render_heat_smoke(tmp_path, capsys):
    out = _run_plot(tmp_path, "h.csv", HEAT_CSV, capsys)
    assert "SM_ACT%" in out and "node01" in out


@needs_plotext
def test_render_line_smoke(tmp_path, capsys):
    out = _run_plot(tmp_path, "l.csv", LINE_CSV, capsys)
    assert "mean" in out


@needs_plotext
def test_render_hist_smoke(tmp_path, capsys):
    many = SUMMARY_CSV + "".join(
        "%d,COMPLETED,1,1,%d,40,%d,30,00:10:00,j\n" % (200 + i, 50 + i, 60 + i) for i in range(5))
    out = _run_plot(tmp_path, "m.csv", many, capsys, extra=["--kind", "hist", "--metric", "GPU%"])
    assert "GPU%" in out


@needs_plotext
def test_render_line_compact(tmp_path, capsys):
    out = _run_plot(tmp_path, "lc.csv", LINE_CSV, capsys, extra=["--compact"])
    assert "job 100" in out and "mean" in out


@needs_plotext
def test_render_line_by_metric(tmp_path, capsys):
    out = _run_plot(tmp_path, "lm.csv", LINE_CSV, capsys, extra=["--by", "metric"])
    assert "mean" in out


_GPU_LINE_CSV = """\
JOBID,EPOCH,TIME,NODE,GPU,GPU%,SM_ACT%,OCC%
100,1000,2020-01-01T00:00:00,node01,0,95,80.0,20.0
100,1060,2020-01-01T00:01:00,node01,0,90,60.0,15.0
"""


def test_identity_columns_are_not_plotted_as_data():
    from sgpu.scope.plot import metric_cols
    header = ["JOBID", "USER", "STATE", "NODE", "NAME", "GPU", "DUR_S", "GPU%", "SM_ACT%"]
    assert metric_cols(header) == ["GPU%", "SM_ACT%"]


@needs_plotext
def test_render_line_charts_gpu_utilization_by_default(tmp_path, capsys):
    out = _run_plot(tmp_path, "lg.csv", _GPU_LINE_CSV, capsys)
    assert "GPU%" in out and "SM_ACT%" in out


@needs_plotext
def test_render_line_charts_pre_rename_csvs(tmp_path, capsys):
    out = _run_plot(tmp_path, "ld.csv", _GPU_LINE_CSV.replace("GPU%", "DUTY%"), capsys)
    assert "DUTY%" in out


@needs_plotext
def test_ts_default_never_charts_both_spellings(tmp_path, capsys):
    both = _GPU_LINE_CSV.replace("GPU%,SM_ACT%", "GPU%,DUTY%,SM_ACT%").replace(
        ",0,95,80.0", ",0,95,95,80.0").replace(",0,90,60.0", ",0,90,90,60.0")
    out = _run_plot(tmp_path, "lb.csv", both, capsys)
    stats = [line for line in out.splitlines() if "mean" in line]
    assert sum(1 for line in stats if "GPU%" in line or "DUTY%" in line) <= 1


@needs_plotext
def test_render_heat_max_rows_note(tmp_path, capsys):
    path = tmp_path / "h.csv"
    path.write_text(HEAT_CSV)
    args = parse_argv(["plot", "-f", str(path), "--no-color", "--max-rows", "1"])
    handle_plot(args)
    assert "showing 1 of 2" in capsys.readouterr().err


def test_plot_no_input_errors(tmp_path):
    args = parse_argv(["plot", "-f", str(tmp_path / "missing.csv")])
    with pytest.raises(ScopeError):
        handle_plot(args)


def _visible(text):
    return [len(_ESC_RE.sub("", ln)) for ln in text.splitlines()] or [0]


_GRID_CSV = "JOBID,EPOCH,TIME,NODE,GPU,GPU%,GMEM%,SM_ACT%\n" + "".join(
    "100,%d,2020-01-01T00:%02d:00,node01,%s,%d,%d,%d\n" % (1000 + 60 * t, t, g, 90 + t, 50 + t, 70 + t)
    for g in "0123" for t in range(4))


def test_gpu_memory_is_charted_by_default():
    assert plot.ts_defaults(["GPU%", "GMEM%", "SM_ACT%", "OCC%"]) == \
        ["GPU%", "GMEM%", "SM_ACT%", "OCC%"]


def test_ts_defaults_still_drops_what_is_absent_and_resolves_the_alias():
    assert plot.ts_defaults(["SM_ACT%"]) == ["SM_ACT%"]
    assert plot.ts_defaults(["GPU%", "DUTY%", "GMEM%"]) == ["GPU%", "GMEM%"]


@pytest.mark.parametrize("spec,expected", [
    ("0", ["0"]),
    ("0,1,2,3", ["0", "1", "2", "3"]),
    (" 0 , 2 ", ["0", "2"]),
    ("0,,1", ["0", "1"]),
    ("0.1,0.2", ["0.1", "0.2"]),
])
def test_gpu_list_parses_a_comma_list(spec, expected):
    assert plot.gpu_list(spec) == expected


@needs_plotext
def test_a_listed_gpu_becomes_a_column(tmp_path, capsys):
    out = _run_plot(tmp_path, "g.csv", _GRID_CSV, capsys,
                    extra=["--by", "metric", "--gpu", "0,1,2,3", "--metric", "GMEM%",
                           "--width", "200"])
    grid = [ln for ln in out.splitlines() if "gpu0" in ln]
    assert grid, out
    assert all(("gpu%d" % g) in grid[0] for g in range(4))


@needs_plotext
def test_the_grid_rows_stay_aligned(tmp_path, capsys):
    out = _run_plot(tmp_path, "ga.csv", _GRID_CSV, capsys,
                    extra=["--by", "metric", "--gpu", "0,1,2,3", "--metric", "GMEM%",
                           "--width", "200"])
    body = "\n".join(ln for ln in out.splitlines() if "┤" in ln or "│" in ln)
    assert body
    assert max(_visible(body)) <= 200


@needs_plotext
def test_a_narrow_terminal_drops_columns_rather_than_overflowing(tmp_path, capsys):
    out = _run_plot(tmp_path, "gn.csv", _GRID_CSV, capsys,
                    extra=["--by", "metric", "--gpu", "0,1,2,3", "--metric", "GMEM%",
                           "--width", "70"])
    charts = out.split("min / mean / max")[0]
    assert max(_visible(charts)) <= 70
    titles = [ln for ln in charts.splitlines() if "gpu0" in ln]
    assert "gpu3" not in titles[0]


@needs_plotext
def test_without_gpu_the_metric_view_still_overlays(tmp_path, capsys):
    out = _run_plot(tmp_path, "go.csv", _GRID_CSV, capsys,
                    extra=["--by", "metric", "--metric", "GMEM%", "--width", "120"])
    titles = [ln for ln in out.splitlines() if "gpu0" in ln and "gpu1" in ln]
    assert not titles
    assert "GMEM%" in out


@needs_plotext
def test_one_listed_gpu_is_not_a_grid(tmp_path, capsys):
    out = _run_plot(tmp_path, "g1.csv", _GRID_CSV, capsys,
                    extra=["--by", "metric", "--gpu", "0", "--metric", "GMEM%",
                           "--width", "120"])
    assert "gpu1" not in out


def test_a_missing_gpu_in_the_list_names_every_one_that_is_absent(tmp_path, capsys):
    with pytest.raises(ScopeError) as exc:
        _run_plot(tmp_path, "gm.csv", _GRID_CSV, capsys,
                  extra=["--gpu", "0,7,9"])
    assert "'7'" in str(exc.value) and "'9'" in str(exc.value)
    assert "0, 1, 2, 3" in str(exc.value)


def test_default_args_carries_every_option_the_subcommand_defines():
    from sgpu.scope import cli
    defined = set(cli.plot_defaults())
    assert defined <= set(vars(plot.default_args()))


def test_every_default_agrees_with_the_subcommand_as_invoked():
    from sgpu.scope import cli
    invoked = vars(cli.parse_argv(["plot"]))
    for name, value in cli.plot_defaults().items():
        assert invoked[name] == value, name


def test_the_three_closed_sets_are_exactly_what_run_can_render():
    assert set(plot.KINDS) == {"auto", "bars", "heat", "hist", "line"}
    assert plot.default_args().kind == "auto"
    assert plot.default_args().by in plot.FACETS
    assert plot.default_args().marker in plot.MARKERS


@pytest.mark.parametrize("flag,bad", [("--kind", "pie"), ("--by", "node"),
                                      ("--marker", "star")])
def test_a_value_outside_the_set_is_refused_rather_than_ignored(flag, bad):
    from sgpu.scope import cli
    with pytest.raises(SystemExit) as exc:
        cli.parse_argv(["plot", flag, bad])
    assert exc.value.code == 2


def test_default_args_applies_overrides():
    args = plot.default_args(kind="line", by="metric", columns=True)
    assert (args.kind, args.by, args.columns) == ("line", "metric", True)
    assert args.gpuid is None and args.compact is False


@needs_plotext
def test_columns_grids_without_naming_the_gpus(tmp_path, capsys):
    out = _run_plot(tmp_path, "gc.csv", _GRID_CSV, capsys,
                    extra=["--by", "metric", "--columns", "--metric", "GMEM%",
                           "--width", "200"])
    titles = [ln for ln in out.splitlines() if "gpu0" in ln]
    assert titles and all(("gpu%d" % g) in titles[0] for g in range(4))


_OVERLAY_CSV = "JOBID,EPOCH,TIME,NODE,GPU,GPU%,SM_ACT%,POWER_W\n" + "".join(
    "100,%d,2020-01-01T00:%02d:00,%s,%s,%d,%d,%d\n" % (1000 + 60 * t, t, n, g, 90 + t, 50 + t, 400)
    for n in ("node01", "node02") for g in "01" for t in range(4))


def _overlay(tmp_path, capsys, width="200"):
    return _run_plot(tmp_path, "ov.csv", _OVERLAY_CSV, capsys,
                     extra=["--by", "gpu", "--columns", "--all", "--width", width])


@needs_plotext
def test_the_overlay_gives_each_node_a_row_and_each_gpu_a_panel(tmp_path, capsys):
    out = _overlay(tmp_path, capsys)
    lines = out.splitlines()
    rows = [i for i, ln in enumerate(lines) if ln.strip() in ("node01", "node02")]
    assert len(rows) == 2, out
    for i in rows:
        assert "gpu0" in lines[i + 1] and "gpu1" in lines[i + 1]


@needs_plotext
def test_the_overlay_beats_the_multinode_branch(tmp_path, capsys):
    out = _overlay(tmp_path, capsys)
    assert "multi-node view charts one metric" not in out
    assert "GPU%" in out and "SM_ACT%" in out


@needs_plotext
def test_the_overlay_drops_watts_and_says_so(tmp_path, capsys):
    out = _overlay(tmp_path, capsys)
    panels = out.split("node01", 1)[1].split("min / mean")[0]
    assert "GPU%" in panels and "SM_ACT%" in panels
    assert "POWER_W" not in panels


@needs_plotext
def test_the_overlay_legends_each_panel(tmp_path, capsys):
    out = _overlay(tmp_path, capsys)
    body = out.split("node01", 1)[1].split("min / mean")[0]
    legended = [ln for ln in body.splitlines() if "┤" in ln and "GPU%" in ln]
    assert legended, body


@needs_plotext
def test_the_overlay_height_grows_with_the_metric_set(tmp_path, capsys):
    csv = _OVERLAY_CSV.replace("GPU%,SM_ACT%,POWER_W", "GPU%,SM_ACT%,TENSOR%,DRAM%,OCC%,POWER_W")
    csv = "\n".join(ln if i == 0 else ln.replace(",400", ",60,70,80,400", 1)
                     for i, ln in enumerate(csv.splitlines()) if ln) + "\n"
    out = _run_plot(tmp_path, "tall.csv", csv, capsys,
                    extra=["--by", "gpu", "--columns", "--all", "--width", "200"])
    body = out.split("node01", 1)[1].split("min / mean")[0]
    assert any("DRAM%" in ln for ln in body.splitlines() if "┤" in ln or "│" in ln), body


@needs_plotext
def test_a_narrow_overlay_wraps_rather_than_drawing_unreadable_panels(tmp_path, capsys):
    out = _overlay(tmp_path, capsys, width="40")
    assert out.count("gpu0") >= 2 and out.count("gpu1") >= 2
    assert [ln.strip() for ln in out.splitlines()].count("node01") == 1


@needs_plotext
def test_the_chart_grades_with_the_configured_palette(tmp_path, monkeypatch):
    import dataclasses

    from sgpu.scope import config as config_module
    config_module.set_config(dataclasses.replace(
        config_module.get_config(),
        palette=config_module.Palette(colors={"inefficient": "magenta",
                                              "good": "color(33)"})))
    seen = {}
    monkeypatch.setattr(plot, "render_bars",
                        lambda cols, rows, args, _c, _t, thr, pal=None:
                        seen.setdefault("pal", pal))
    path = tmp_path / "s.csv"
    path.write_text(SUMMARY_CSV)
    args = parse_argv(
        ["plot", "-f", str(path), "--no-color", "--kind", "bars"])
    handle_plot(args)
    palette = seen["pal"]
    assert plot.grade("GPU%", 5.0, THRESHOLDS, palette) == "magenta"
    assert plot.grade("GPU%", 90.0, THRESHOLDS, palette) == "color(33)"
    assert plot.grade("RUNTIME", 5, THRESHOLDS, palette) == "white"


def test_a_configured_colour_is_valid_as_a_rich_background():
    from sgpu.scope.config import Palette, valid_colour
    for colour in Palette().colors.values():
        assert valid_colour(colour)
    assert valid_colour("color(200)") and not valid_colour("puce")


@pytest.mark.usefixtures("hermetic_config")
def test_ts_defaults_follow_the_plot_config(tmp_path):
    from sgpu.scope import config as config_module
    from sgpu.scope.config import load_config

    columns = ["JOBID", "GPU%", "SM_ACT%", "TENSOR%", "DRAM%", "POWER_W"]
    assert plot.ts_defaults(columns) == ["GPU%", "SM_ACT%", "TENSOR%", "DRAM%"]

    path = tmp_path / "c.toml"
    path.write_text('[plot]\nmetrics = ["sm_act", "power"]\n')
    config_module.set_config(load_config(str(path)))
    assert plot.ts_defaults(columns) == ["SM_ACT%", "POWER_W"]
    assert plot.ts_defaults(["JOBID", "SM_ACT%"]) == ["SM_ACT%"]


@pytest.mark.usefixtures("hermetic_config")
def test_plot_palette_and_caps_come_from_config(tmp_path):
    from sgpu.scope import config as config_module
    from sgpu.scope.config import load_config

    path = tmp_path / "c.toml"
    path.write_text("[plot]\npalette = [1, 2]\nmax_rows = 7\npanels = 3\n")
    config_module.set_config(load_config(str(path)))
    assert plot.palette() == [1, 2]
    assert plot.heat_max_rows() == 7
    assert plot.panel_cap() == 3


@pytest.mark.usefixtures("hermetic_config")
@needs_plotext
def test_max_rows_flag_beats_the_config(tmp_path, capsys):
    from sgpu.scope import config as config_module
    from sgpu.scope.config import load_config

    path = tmp_path / "c.toml"
    path.write_text("[plot]\nmax_rows = 2\n")
    config_module.set_config(load_config(str(path)))

    csv = tmp_path / "heat.csv"
    csv.write_text("JOBID,NODE,GPU,DUR_S,GPU%\n"
                   + "".join("1,n%d,0,60,10\n" % i for i in range(5)))
    plot.run(plot.default_args(file=str(csv)))
    assert "showing 2 of 5" in capsys.readouterr().err

    plot.run(plot.default_args(file=str(csv), max_rows=4))
    assert "showing 4 of 5" in capsys.readouterr().err


@needs_plotext
def test_watts_stay_off_a_shared_axis(tmp_path, capsys):
    csv = tmp_path / "ts.csv"
    csv.write_text(
        "JOBID,USER,EPOCH,TIME,NODE,GPU,GPU%,POWER_W\n"
        + "".join("1,alice,%d,2020-01-01T00:%02d:00,n1,0,90,500\n" % (1000 + 60 * t, t)
                  for t in range(4)))

    plot.run(plot.default_args(file=str(csv), kind="line", by="gpu", all_=True,
                               no_color=True, width=80, height=12))
    shared = capsys.readouterr().out
    assert "GPU%" in shared
    assert "POWER_W" not in shared

    plot.run(plot.default_args(file=str(csv), kind="line", by="metric", all_=True,
                               no_color=True, width=80, height=12))
    per_metric = capsys.readouterr().out
    assert "POWER_W" in per_metric
