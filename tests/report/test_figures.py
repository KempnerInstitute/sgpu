import ast
import pathlib

import pytest

from sgpu.report import collect, figures
from sgpu.scope import config
from tests.extras import needs_bokeh


def _series(metric="GPU%", values=(1.0, 2.0, 3.0), gpu="0", node="n1"):
    return collect.Series(jobid="1", node=node, gpu=gpu, model="H100", metric=metric,
                          stamps=[1000, 1060, 1120], values=list(values))


def _palette():
    return config.load_config(None).plot.palette


def _figs(layout):
    from bokeh.models import Plot
    out = []
    stack = [layout]
    while stack:
        node = stack.pop()
        if isinstance(node, Plot):
            out.append(node)
        for attr in ("children", "tabs", "child"):
            kids = getattr(node, attr, None)
            if kids is None:
                continue
            if isinstance(kids, (list, tuple)):
                for kid in kids:
                    stack.append(kid[0] if isinstance(kid, (list, tuple)) and kid else kid)
            else:
                stack.append(kids)
    return out


def _colours_in(panel):
    return [r.glyph.line_color for r in panel.renderers if hasattr(r, "glyph")]


def test_bokeh_is_not_imported_at_module_scope():
    tree = ast.parse(pathlib.Path(figures.__file__).read_text())
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = {a.name for n in top if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module or "" for n in top if isinstance(n, ast.ImportFrom)}
    assert not any(str(n).startswith("bokeh") for n in names), sorted(names)


def test_the_colours_module_pulls_in_no_bokeh_either():
    from sgpu.report import colours
    tree = ast.parse(pathlib.Path(colours.__file__).read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
    assert not any(str(n).startswith("bokeh") for n in names), sorted(names)


@needs_bokeh
def test_the_selectable_panel_can_drag_select_a_region():
    from bokeh.models import BoxZoomTool, WheelZoomTool
    layout, _keys = figures.selector([_series()], _palette())
    detail = _figs(layout)[0]
    assert isinstance(detail.toolbar.active_drag, BoxZoomTool)
    assert isinstance(detail.toolbar.active_scroll, WheelZoomTool)


@needs_bokeh
def test_the_grid_activates_its_MERGED_toolbar():
    from bokeh.models import BoxZoomTool, WheelZoomTool
    grid = figures.per_metric([_series(metric="M%d" % i) for i in range(4)], _palette())
    for name, tool, kind in (("drag", grid.toolbar.active_drag, BoxZoomTool),
                             ("scroll", grid.toolbar.active_scroll, WheelZoomTool)):
        assert tool is not None, "no active %s tool on the merged toolbar" % name
        inner = getattr(tool, "tools", None) or [tool]
        assert any(isinstance(one, kind) for one in inner), (name, tool)


@needs_bokeh
def test_every_series_renderer_reaches_the_emitted_document():
    from bokeh.embed import components

    series = [_series(gpu=g, metric=m) for g in ("0", "1")
              for m in ("GPU%", "SM_ACT%", "POWER_W")]
    layout, keys = figures.selector(series, _palette())
    script, _div = components(layout)
    assert len(keys) == len(series)
    assert script.count('"name":"GlyphRenderer"') == len(series), \
        "%d of %d renderers reached the page" % (
            script.count('"name":"GlyphRenderer"'), len(series))


@needs_bokeh
def test_the_page_looks_no_model_up_by_name():
    from bokeh.embed import components

    layout, _keys = figures.selector([_series()], _palette())
    script, _div = components(layout)
    assert "get_model_by_name" not in script
    assert "Bokeh.documents" not in script


@needs_bokeh
def test_every_grid_panel_shares_ONE_x_range():
    grid = figures.per_metric([_series(metric="M%d" % i) for i in range(6)], _palette())
    panels = _figs(grid)
    assert len(panels) == 6
    assert len({id(f.x_range) for f in panels}) == 1


@needs_bokeh
def test_lines_in_one_panel_are_always_told_apart():
    series = [_series(gpu="0"), _series(gpu="1"), _series(gpu="2")]
    panel = _figs(figures.per_metric(series, _palette()))[0]
    assert len(set(_colours_in(panel))) == 1, "one metric drew in several colours"
    dashes = [r.glyph.line_dash for r in panel.renderers]
    assert len(dashes) == 3 and len({tuple(d) for d in dashes}) == 3, dashes

    overlaid = [_series(metric="GPU%"), _series(metric="GMEM%"), _series(metric="SM_ACT%")]
    panel = _figs(figures.overlay(overlaid, _palette()))[0]
    got = _colours_in(panel)
    assert len(got) == 3 and len(set(got)) == 3, got


@needs_bokeh
def test_a_metric_keeps_one_colour_across_every_chart_on_the_page():
    from bokeh.models import GlyphRenderer

    series = [_series(gpu=g, metric=m) for g in ("0", "1") for m in ("GPU%", "SM_ACT%")]
    pal = _palette()

    layout, keys = figures.selector(series, pal)
    focused = _figs(layout)[0]
    rends = [r for r in focused.renderers if isinstance(r, GlyphRenderer)]
    focus_colour = {k[2]: r.glyph.line_color for k, r in zip(keys, rends)}

    grid_panel = [p for p in _figs(figures.per_metric(series, pal))
                  if p.title.text == "GPU%"][0]
    assert set(_colours_in(grid_panel)) == {focus_colour["GPU%"]}

    overlay_panel = _figs(figures.overlay(series, pal))[0]
    assert focus_colour["GPU%"] in _colours_in(overlay_panel)


@needs_bokeh
def test_the_colours_are_the_configured_palette_not_a_private_list():
    series = [_series(metric="GPU%"), _series(metric="SM_ACT%")]
    stock = _colours_in(_figs(figures.overlay(series, _palette()))[0])
    odd = _colours_in(_figs(figures.overlay(series, (21, 231)))[0])
    assert odd == ["#0000ff", "#ffffff"], odd
    assert odd != stock


@needs_bokeh
def test_an_empty_palette_still_draws_rather_than_raising():
    panel = _figs(figures.per_metric([_series()], ()))[0]
    assert _colours_in(panel) == ["#7f7f7f"]


@needs_bokeh
def test_chart_text_is_darker_than_bokehs_default():
    layout, _keys = figures.selector([_series()], _palette())
    fig = _figs(layout)[0]
    assert figures.INK != "#444444"
    for axis in list(fig.xaxis) + list(fig.yaxis):
        assert axis.major_label_text_color == figures.INK
        assert axis.axis_label_text_color == figures.INK
    assert fig.title.text_color == figures.INK
    panel = _figs(figures.per_metric([_series()], _palette()))[0]
    assert panel.xaxis[0].major_label_text_color == figures.INK


@needs_bokeh
def test_every_control_carries_the_darker_label_style():
    from bokeh.models import Dropdown, MultiChoice, MultiSelect

    layout, _keys = figures.selector([_series()], _palette())
    controls = _of_type(layout, (MultiChoice, MultiSelect, Dropdown))
    assert controls
    for control in controls:
        css = "".join(sheet.css for sheet in control.stylesheets)
        assert figures.INK in css, "%s has no darker label style" % type(control).__name__


@needs_bokeh
def test_the_overlay_carries_percentages_only():
    series = [_series(metric="GPU%"), _series(metric="POWER_W", values=(300., 410., 350.))]
    overlaid = _figs(figures.overlay(series, _palette()))
    assert len(overlaid) == 1
    assert len(_colours_in(overlaid[0])) == 1, "watts reached the overlay"
    assert figures.dropped_from_overlay(series) == ["POWER_W"]

    titles = [f.title.text for f in _figs(figures.per_metric(series, _palette()))]
    assert "POWER_W" in titles, titles


@needs_bokeh
def test_the_two_shapes_are_scopes_two_shapes():
    series = [_series(gpu=g, metric=m) for g in ("0", "1") for m in ("GPU%", "GMEM%")]
    assert sorted(f.title.text for f in _figs(figures.per_metric(series, _palette()))) \
        == ["GMEM%", "GPU%"]
    assert sorted(f.title.text for f in _figs(figures.overlay(series, _palette()))) \
        == ["n1 gpu0", "n1 gpu1"]


@needs_bokeh
def test_a_gap_stays_a_gap():
    panel = _figs(figures.per_metric([_series(values=(1.0, None, 3.0))], _palette()))[0]
    assert panel.renderers[0].data_source.data["v"][1] is None, "a gap was filled in"


@needs_bokeh
def test_a_metric_with_no_samples_says_so_rather_than_vanishing():
    from bokeh.models import Label
    panel = _figs(figures.per_metric([_series(values=(None, None, None))], _palette()))[0]
    labels = [r for r in panel.center if isinstance(r, Label)]
    assert labels and "no samples" in labels[0].text
    assert not panel.renderers, "an unmeasured metric got a line"


def test_nothing_to_draw_is_None_rather_than_an_empty_box():
    assert figures.per_metric([], _palette()) is None
    assert figures.overlay([], _palette()) is None
    assert figures.selector([], _palette()) == (None, [])
    assert figures.overlay([_series(metric="POWER_W")], _palette()) is None


@needs_bokeh
def test_the_bundle_leaves_out_what_a_line_chart_never_touches():
    js = figures.resources().js_raw
    assert sum(len(s) for s in js) < 2 * 1048576, "the bundle grew past the core component"
    joined = " ".join(js).lower()
    assert "mathjax" not in joined[:200000]


def test_the_missing_message_names_the_package_and_what_still_works():
    text = figures.missing()
    assert "bokeh" in text and "--show table" in text and "pip install" in text


@needs_bokeh
def test_all_three_controls_reach_the_page_wired_to_the_toggle():
    from bokeh.models import CustomJS, Dropdown, MultiChoice, MultiSelect

    series = [_series(node=n, gpu=g, metric=m) for n in ("n1", "n2")
              for g in ("0", "1") for m in ("GPU%", "SM_ACT%")]
    layout, _keys = figures.selector(series, _palette())
    controls = _of_type(layout, (MultiChoice, MultiSelect, Dropdown))
    kinds = {type(c).__name__ for c in controls}
    assert kinds == {"MultiChoice", "MultiSelect", "Dropdown"}, kinds
    assert len([c for c in controls if isinstance(c, MultiChoice)]) == 2

    for control in controls:
        if isinstance(control, Dropdown):
            hooked = any(isinstance(cb, CustomJS)
                         for cbs in control.js_event_callbacks.values() for cb in cbs)
            assert hooked, "the preset button fires nothing"
        else:
            hooked = any(isinstance(cb, CustomJS)
                         for cbs in control.js_property_callbacks.values() for cb in cbs)
            assert hooked, "%s fires nothing" % control.title


@needs_bokeh
def test_the_controls_offer_every_node_gpu_and_metric_the_series_hold():
    from bokeh.models import MultiChoice, MultiSelect

    series = [_series(node=n, gpu=g, metric=m) for n in ("n1", "n2")
              for g in ("0", "1", "2") for m in ("GPU%", "POWER_W", "CPU%")]
    layout, _keys = figures.selector(series, _palette())
    picks = {c.title: c for c in _of_type(layout, (MultiChoice, MultiSelect))}
    assert set(picks["nodes"].options) == {"n1", "n2"}
    assert set(picks["GPUs"].options) == {"0", "1", "2"}
    assert set(picks["metrics"].options) == {"GPU%", "POWER_W", "CPU%"}


@needs_bokeh
def test_the_opening_view_is_one_unit_not_every_line_at_once():
    from bokeh.models import GlyphRenderer

    series = [_series(node=n, gpu=g, metric=m) for n in ("n1", "n2")
              for g in ("0", "1") for m in ("GPU%", "SM_ACT%", "POWER_W")]
    layout, keys = figures.selector(series, _palette())
    fig = _figs(layout)[0]
    shown = [k for k, r in zip(keys, [r for r in fig.renderers
                                      if isinstance(r, GlyphRenderer)]) if r.visible]
    assert shown, "nothing was visible at all"
    assert len({(k[0], k[1]) for k in shown}) == 1, "more than one unit opened: %s" % shown
    assert all(k[2] != "POWER_W" for k in shown), shown


@needs_bokeh
def test_watts_are_drawn_against_their_own_axis():
    from bokeh.models import GlyphRenderer, LinearAxis

    series = [_series(metric="GPU%"), _series(metric="POWER_W", values=(300., 410., 350.))]
    layout, keys = figures.selector(series, _palette())
    fig = _figs(layout)[0]
    scales = {k[2]: r.y_range_name
              for k, r in zip(keys, [r for r in fig.renderers
                                     if isinstance(r, GlyphRenderer)])}
    assert scales["GPU%"] == "default"
    assert scales["POWER_W"] == figures.SECOND_SCALE
    assert figures.SECOND_SCALE in fig.extra_y_ranges
    assert len([a for a in fig.right if isinstance(a, LinearAxis)]) == 1


@needs_bokeh
def test_percentages_alone_need_no_second_axis():
    layout, _keys = figures.selector(
        [_series(metric="GPU%"), _series(metric="SM_ACT%")], _palette())
    fig = _figs(layout)[0]
    assert not fig.extra_y_ranges
    assert not fig.right


@needs_bokeh
def test_a_units_metrics_share_one_source():
    from bokeh.models import ColumnDataSource, GlyphRenderer

    series = [_series(node="n1", gpu=g, metric=m) for g in ("0", "1")
              for m in ("GPU%", "SM_ACT%", "POWER_W")]
    layout, _keys = figures.selector(series, _palette())
    fig = _figs(layout)[0]
    sources = {id(r.data_source) for r in fig.renderers if isinstance(r, GlyphRenderer)}
    assert len(sources) == 2, "expected one source per unit, got %d" % len(sources)
    one = [r for r in fig.renderers if isinstance(r, GlyphRenderer)][0].data_source
    assert isinstance(one, ColumnDataSource)
    assert "t" in one.data and one.data["t"], "the shared time column is missing"
    assert {"GPU%", "SM_ACT%", "POWER_W"} <= set(one.data)


@needs_bokeh
def test_the_preset_button_sets_the_metric_list():
    from bokeh.models import Dropdown

    layout, _keys = figures.selector(
        [_series(metric=m) for m in ("GPU%", "POWER_W", "CPU%")], _palette())
    button = _of_type(layout, (Dropdown,))[0]
    assert not hasattr(button, "value") or "value" not in button.properties()
    assert [item[1] for item in button.menu] == [key for _label, key in figures.PRESETS]
    code = "".join(cb.code for cbs in button.js_event_callbacks.values() for cb in cbs)
    assert "metrics.value" in code, "the preset does not set the metric list"


def _of_type(layout, kinds):
    out, stack = [], [layout]
    while stack:
        node = stack.pop()
        if isinstance(node, kinds):
            out.append(node)
        kids = getattr(node, "children", None)
        if isinstance(kids, (list, tuple)):
            for kid in kids:
                stack.append(kid[0] if isinstance(kid, (list, tuple)) and kid else kid)
    return out


_HARNESS = r"""
var FAILED = [];
function ok(c, what) { if (!c) { FAILED.push(what); } }
var keys = [], rends = [];
["n1", "n2"].forEach(function (n) {
  ["0", "1"].forEach(function (g) {
    ["GPU%", "SM_ACT%", "POWER_W"].forEach(function (m) {
      keys.push([n, g, m]); rends.push({visible: false});
    });
  });
});
var nodes = {value: ["n1"]}, gpus = {value: ["0"]}, metrics = {value: ["GPU%", "SM_ACT%"]};
function shown() {
  return keys.filter(function (_k, i) { return rends[i].visible; })
             .map(function (k) { return k.join("|"); });
}
function toggle() { __TOGGLE__ }

toggle();
ok(shown().length === 2, "one unit's two metrics, got " + shown().length);
ok(shown().indexOf("n1|0|GPU%") >= 0, "the selected series was not drawn");
ok(shown().indexOf("n1|0|POWER_W") < 0, "an unselected metric was drawn");
gpus.value = ["0", "1"]; toggle();
ok(shown().length === 4, "adding a GPU should give 4, got " + shown().length);
nodes.value = ["n1", "n2"]; toggle();
ok(shown().length === 8, "adding a node should give 8, got " + shown().length);
metrics.value = ["POWER_W"]; toggle();
ok(shown().length === 4 && shown().every(function (s) { return s.indexOf("POWER_W") > 0; }),
   "switching metrics did not isolate POWER_W: " + shown());
gpus.value = []; toggle();
ok(shown().length === 0, "deselecting every GPU should draw nothing");

var all_metrics = ["GPU%", "SM_ACT%", "POWER_W"];
var groups = {pct: ["GPU%", "SM_ACT%"], gpu: all_metrics, host: []};
var cb_obj = {item: "pct"};
function preset() { __PRESET__ }
metrics.value = []; preset();
ok(metrics.value.join(",") === "GPU%,SM_ACT%", "preset pct set " + metrics.value);
cb_obj.item = "all"; preset();
ok(metrics.value.length === 3, "preset all set " + metrics.value);
cb_obj.item = "nonsense"; preset();
ok(Array.isArray(metrics.value) && metrics.value.length === 0,
   "an unknown preset must clear, not crash: " + metrics.value);

console.log(FAILED.length ? "FAILED: " + FAILED.join("; ") : "OK");
"""


def test_the_callbacks_do_what_the_controls_promise(tmp_path):
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        import pytest
        pytest.skip("no node to run the page's own JS")
    script = tmp_path / "toggle.js"
    script.write_text(_HARNESS.replace("__TOGGLE__", figures._TOGGLE_JS)
                              .replace("__PRESET__", figures._PRESET_JS))
    done = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "OK", done.stdout


def test_the_focused_chart_is_never_narrower_than_the_grid_below_it():
    card = 2 * (figures.FOCUS_CARD_PAD + figures.FOCUS_CARD_BORDER)
    assert figures.DETAIL_WIDTH + card >= figures.COLUMNS * figures.PANEL_WIDTH
    assert figures.DETAIL_WIDTH + card == figures.COLUMNS * figures.PANEL_WIDTH
    assert figures.DETAIL_HEIGHT > figures.PANEL_HEIGHT


def test_the_card_padding_the_width_subtracts_is_the_padding_the_css_applies():
    from sgpu.report import page
    assert "padding:2px %dpx" % figures.FOCUS_CARD_PAD in page.STYLE
    assert "__PAD__" not in page.STYLE
    assert "border:1px solid" in page.STYLE


@needs_bokeh
def test_the_focused_trace_is_heavier_than_the_grids():
    from bokeh.models import GlyphRenderer

    assert figures.DETAIL_LINE > figures.PANEL_LINE
    layout, _keys = figures.selector([_series()], _palette())
    focused = [r for r in _figs(layout)[0].renderers if isinstance(r, GlyphRenderer)]
    panel = _figs(figures.per_metric([_series()], _palette()))[0]
    assert focused[0].glyph.line_width == figures.DETAIL_LINE
    assert panel.renderers[0].glyph.line_width == figures.PANEL_LINE
    assert panel.renderers[0].glyph.line_width < focused[0].glyph.line_width


@needs_bokeh
def test_every_figure_gets_the_pages_own_ground():
    def grounds(built):
        return {f.background_fill_color for f in _figs(built)}

    pal = _palette()
    series = [_series(metric="GPU%"), _series(metric="SM_ACT%")]
    assert grounds(figures.selector(series, pal)[0]) == {figures.PLOT_BG}
    assert grounds(figures.overlay(series, pal)) == {figures.PLOT_BG}
    assert grounds(figures.per_metric(series, pal)) == {figures.PLOT_BG}
    assert figures.PLOT_BG != "#ffffff", "the ground is indistinguishable from the page"


def _luminance(value):
    c = value.lstrip("#")
    parts = []
    for i in (0, 2, 4):
        v = int(c[i:i + 2], 16) / 255.0
        parts.append(v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4)
    return 0.2126 * parts[0] + 0.7152 * parts[1] + 0.0722 * parts[2]


def _contrast(one, two):
    a, b = _luminance(one), _luminance(two)
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


@pytest.mark.parametrize("name", sorted(figures.THEMES))
def test_the_rules_sit_between_the_ground_and_the_ink(name):
    theme = figures.THEMES[name]
    ground, rule, ink = (_luminance(theme[k]) for k in ("plot_bg", "rule", "ink"))
    assert min(ground, ink) < rule < max(ground, ink), name
    assert _contrast(theme["plot_bg"], theme["ink"]) >= 4.5, name


@needs_bokeh
def test_the_ground_under_the_labels_contrasts_with_the_labels():
    pal = _palette()
    series = [_series(metric="GPU%"), _series(metric="POWER_W", values=(300., 410., 350.))]
    for name, built in (("selector", figures.selector(series, pal)[0]),
                        ("overlay", figures.overlay(series, pal)),
                        ("per_metric", figures.per_metric(series, pal))):
        for fig in _figs(built):
            ground = fig.border_fill_color
            assert ground is not None, \
                "%s: the label margin is transparent, so the page decides the contrast" % name
            assert _contrast(figures.INK, ground) >= 4.5, \
                "%s: labels at %.2f:1 on %s" % (name, _contrast(figures.INK, ground), ground)


@needs_bokeh
def test_the_chart_does_not_depend_on_the_readers_colour_scheme():
    layout, _keys = figures.selector([_series()], _palette())
    fig = _figs(layout)[0]
    built = figures.THEMES[figures.DEFAULT_THEME]
    for which, ground in (("plotting area", fig.background_fill_color),
                          ("margin", fig.border_fill_color)):
        assert ground is not None, "the chart's %s borrows the page's ground" % which
    assert fig.background_fill_color == built["plot_bg"]
    assert fig.border_fill_color == built["margin_bg"]
    grounds = [_luminance(fig.background_fill_color), _luminance(fig.border_fill_color)]
    assert all(g > 0.5 for g in grounds) or all(g <= 0.5 for g in grounds), grounds


@needs_bokeh
def test_every_axis_on_every_view_carries_a_label():
    pal = _palette()
    series = [_series(metric="GPU%"), _series(metric="SM_ACT%")]
    for name, built in (("selector", figures.selector(series, pal)[0]),
                        ("overlay", figures.overlay(series, pal)),
                        ("per_metric", figures.per_metric(series, pal))):
        for fig in _figs(built):
            assert fig.xaxis[0].axis_label, "%s: no x label" % name
            assert fig.yaxis[0].axis_label, "%s: no y label" % name


@needs_bokeh
def test_the_labels_are_upright_rather_than_bokehs_italic():
    layout, _keys = figures.selector([_series()], _palette())
    for fig in (_figs(layout)[0], _figs(figures.per_metric([_series()], _palette()))[0]):
        axis = fig.xaxis[0]
        assert axis.axis_label_text_font_style != "italic"
        assert axis.axis_label_text_color == figures.INK


def test_the_y_label_names_the_unit_not_the_column():
    assert figures.unit_of("GPU%") == "percent"
    assert figures.unit_of("POWER_W") == "watts"
    assert figures.unit_of("ENERGY_kWh") == "kWh"
    assert figures.unit_of("TEMP_C") == "°C"
    assert figures.unit_of("SMCLK_MHz") == "MHz"
    assert figures.unit_of("ENGINE") == "ENGINE", "an unknown header must still label itself"
    assert figures.units_label(["POWER_W", "PWRmax_W"]) == "watts"
    assert figures.units_label(["POWER_W", "TEMP_C"]) == "POWER_W, TEMP_C"


@needs_bokeh
def test_a_selection_of_one_kind_leaves_no_empty_axis():
    layout, keys = figures.selector(
        [_series(metric="POWER_W", values=(300.0, 410.0, 350.0))], _palette())
    fig = _figs(layout)[0]
    assert not fig.right, "a second axis was added with nothing to separate"
    assert fig.yaxis[0].axis_label == "watts", fig.yaxis[0].axis_label

    layout, _keys = figures.selector(
        [_series(metric="GPU%"), _series(metric="POWER_W", values=(300.0, 410.0, 350.0))],
        _palette())
    fig = _figs(layout)[0]
    assert len(fig.right) == 1 and fig.right[0].axis_label == "watts"
    assert fig.yaxis[0].axis_label == "percent"


def test_both_palettes_are_legible_on_their_own_ground():
    for name, theme in figures.THEMES.items():
        for ground in ("margin_bg", "plot_bg"):
            got = _contrast(theme["ink"], theme[ground])
            assert got >= 7.0, "%s: labels at %.2f:1 on %s" % (name, got, ground)
        assert 1.5 <= _contrast(theme["rule"], theme["plot_bg"]) <= 5.0, name


def test_the_two_palettes_are_actually_different_and_opposite():
    light, dark = figures.THEMES["light"], figures.THEMES["dark"]
    assert _luminance(light["plot_bg"]) > 0.5 > _luminance(dark["plot_bg"])
    assert _luminance(light["ink"]) < 0.5 < _luminance(dark["ink"])


@needs_bokeh
def test_the_picker_holds_the_figures_rather_than_their_names():
    from bokeh.embed import components

    pal = _palette()
    layout, _keys = figures.selector([_series()], pal)
    grid = figures.per_metric([_series()], pal)
    found = figures.plots(layout) + figures.plots(grid)
    assert len(found) == 2, found

    pick = figures.theme_picker(found)
    assert list(pick.labels) == list(figures.THEME_MODES)
    script, _divs = components([pick, layout, grid])
    assert "get_model_by_name" not in script
    assert "Bokeh.documents" not in script
    assert "change:active" in script and "document_ready" in script
    assert figures.THEMES["dark"]["plot_bg"] in script


@needs_bokeh
def test_a_page_with_no_figures_grows_no_picker():
    assert figures.theme_picker([]) is None


@needs_bokeh
def test_the_control_labels_follow_the_pages_token_rather_than_a_literal():
    layout, _keys = figures.selector([_series()], _palette())
    from bokeh.models import MultiSelect
    control = _of_type(layout, (MultiSelect,))[0]
    css = "".join(sheet.css for sheet in control.stylesheets)
    assert "var(--fg" in css, css
    assert figures.INK in css, "no fallback for a widget rendered before the stylesheet"


_THEME_HARNESS = r"""
var FAILED = [];
function ok(c, what) { if (!c) { FAILED.push(what); } }

var themes = __THEMES__;
function newFig() {
  return {title: {}, below: [{}], left: [{}], right: [], above: [],
          center: [{grid_line_color: "x"}, {label_text_color: "x"}]};
}
var figs = [newFig(), newFig()];
var pick = {active: 0};
var STORE = {};
var THROWS = false;
var PREFERS_DARK = false;
global.window = {
  localStorage: {
    getItem: function (k) {
      if (THROWS) { throw new Error("opaque origin"); }
      return k in STORE ? STORE[k] : null;
    },
    setItem: function (k, v) {
      if (THROWS) { throw new Error("opaque origin"); }
      STORE[k] = v;
    }
  },
  matchMedia: function (_q) { return {matches: PREFERS_DARK}; }
};
var ROOT = {attrs: {},
  setAttribute: function (k, v) { this.attrs[k] = v; },
  removeAttribute: function (k) { delete this.attrs[k]; }};
global.document = {documentElement: ROOT};

function run(init_) { var init = init_; __CODE__ }

function groundsAre(t) {
  return figs.every(function (f) {
    return f.background_fill_color === t.plot_bg
        && f.border_fill_color === t.margin_bg
        && f.below[0].major_label_text_color === t.ink
        && f.center[0].grid_line_color === t.rule
        && f.center[1].label_text_color === t.ink
        && f.title.text_color === t.ink;
  });
}

pick.active = 2; run(false);
ok(groundsAre(themes.dark), "clicking dark did not repaint the figures");
ok(ROOT.attrs["data-theme"] === "dark", "the page CSS was not told");
ok(STORE["sgpu-theme"] === "dark", "the choice was not remembered");

PREFERS_DARK = true;
pick.active = 1; run(false);
ok(groundsAre(themes.light), "an explicit light choice lost to the browser preference");
ok(ROOT.attrs["data-theme"] === "light", "light must be stamped, not inferred");

pick.active = 0; run(false);
ok(groundsAre(themes.dark), "auto did not follow a dark browser preference");
ok(!("data-theme" in ROOT.attrs), "auto must remove the attribute, not set one");
PREFERS_DARK = false; run(false);
ok(groundsAre(themes.light), "auto did not follow a light browser preference");

STORE["sgpu-theme"] = "dark"; pick.active = 0; run(true);
ok(pick.active === 2, "the control did not move to the remembered choice");
ok(groundsAre(themes.dark), "the remembered choice was not painted at load");

delete STORE["sgpu-theme"]; pick.active = 0; PREFERS_DARK = true; run(true);
ok(groundsAre(themes.dark), "a fresh load ignored the browser preference");

THROWS = true; pick.active = 2;
try { run(false); ok(groundsAre(themes.dark), "a throwing localStorage broke the repaint"); }
catch (err) { ok(false, "a throwing localStorage escaped: " + err.message); }
try { run(true); ok(true, "load survives a throwing localStorage"); }
catch (err) { ok(false, "load threw: " + err.message); }

console.log(FAILED.length ? "FAILED: " + FAILED.join("; ") : "OK");
"""


def test_the_theme_callback_repaints_both_the_charts_and_the_page(tmp_path):
    import json
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        import pytest
        pytest.skip("no node to run the page's own JS")
    code = figures._THEME_JS.replace("__MODES__", json.dumps(list(figures.THEME_MODES)))
    script = tmp_path / "theme.js"
    script.write_text(_THEME_HARNESS.replace("__THEMES__", json.dumps(figures.THEMES))
                                    .replace("__CODE__", code))
    done = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "OK", done.stdout


@needs_bokeh
def test_a_small_percentage_is_not_scaled_against_watts():
    from bokeh.models import Range1d

    series = [_series(metric="SM_ACT%", values=(3.0, 2.8, 3.1)),
              _series(metric="POWER_W", values=(300.0, 620.0, 410.0))]
    layout, keys = figures.selector(series, _palette())
    fig = _figs(layout)[0]

    assert isinstance(fig.y_range, Range1d), "the percentage axis is being fitted to data"
    assert (fig.y_range.start, fig.y_range.end) == figures.PCT_RANGE

    right = fig.extra_y_ranges[figures.SECOND_SCALE]
    assert right.only_visible is True
    assert len(right.renderers) == 1, "the watts axis is following the percentage lines"


@needs_bokeh
def test_no_fitted_range_is_set_by_a_line_nobody_can_see():
    pal = _palette()
    series = [_series(gpu=g, metric="POWER_W", values=(300.0, 620.0, 410.0))
              for g in ("0", "1")]
    for name, built in (("selector", figures.selector(series, pal)[0]),
                        ("per_metric", figures.per_metric(series, pal))):
        for fig in _figs(built):
            fitted = [r for r in [fig.y_range] + list(fig.extra_y_ranges.values())
                      if hasattr(r, "only_visible")]
            for one in fitted:
                assert one.only_visible is True, "%s: a hidden line can set the scale" % name


@needs_bokeh
def test_a_percentage_axis_is_fixed_and_anything_else_is_fitted():
    from bokeh.models import DataRange1d, Range1d

    pal = _palette()
    watts = _series(metric="POWER_W", values=(300.0, 620.0, 410.0))

    fig = _figs(figures.selector([watts], pal)[0])[0]
    assert isinstance(fig.y_range, DataRange1d)
    assert fig.y_range.start == 0, "a fitted range should still start at zero"

    panels = {f.title.text: f for f in _figs(figures.per_metric([_series(metric="GPU%"),
                                                                 watts], pal))}
    assert isinstance(panels["GPU%"].y_range, Range1d)
    assert (panels["GPU%"].y_range.start, panels["GPU%"].y_range.end) == figures.PCT_RANGE
    assert isinstance(panels["POWER_W"].y_range, DataRange1d)

    for fig in _figs(figures.overlay([_series(gpu=g, metric="GPU%") for g in ("0", "1")],
                                     pal)):
        assert isinstance(fig.y_range, Range1d)
        assert (fig.y_range.start, fig.y_range.end) == figures.PCT_RANGE


def test_the_charts_are_built_in_the_default_theme():
    built = figures.THEMES[figures.DEFAULT_THEME]
    assert (figures.INK, figures.RULE) == (built["ink"], built["rule"])
    assert (figures.PLOT_BG, figures.MARGIN_BG) == (built["plot_bg"], built["margin_bg"])
    assert figures.DEFAULT_THEME in figures.THEMES


@needs_bokeh
def test_the_picker_opens_on_the_theme_the_page_was_built_in():
    pal = _palette()
    layout, _keys = figures.selector([_series()], pal)
    pick = figures.theme_picker(_figs(layout))
    assert pick is not None
    assert pick.labels[pick.active] == figures.DEFAULT_THEME


def test_auto_is_still_reachable_and_still_means_ask_the_browser():
    assert "auto" in figures.THEME_MODES
    assert 'removeAttribute("data-theme")' in figures._THEME_JS
    assert "prefers-color-scheme: dark" in figures._THEME_JS
    assert "localStorage.getItem" in figures._THEME_JS
