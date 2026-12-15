import importlib.util
from collections.abc import Sequence

from . import colours as _colours

COLUMNS = 3

PANEL_WIDTH = 380
PANEL_HEIGHT = 215

FOCUS_CARD_PAD = 16
FOCUS_CARD_BORDER = 1
DETAIL_WIDTH = COLUMNS * PANEL_WIDTH - 2 * (FOCUS_CARD_PAD + FOCUS_CARD_BORDER)
DETAIL_HEIGHT = 420

DETAIL_LINE = 2.2
PANEL_LINE = 1.1

TOOLS = "xpan,xwheel_zoom,box_zoom,hover,reset,save"

DETAIL_TOOLS = "box_zoom,xwheel_zoom,pan,hover,reset,save"

SECOND_SCALE = "units"

PRESETS = (("every percentage", "pct"),
           ("GPU only", "gpu"),
           ("host CPU and memory", "host"),
           ("everything", "all"))


THEMES = {
    "light": {"plot_bg": "#fafafa", "margin_bg": "#ffffff",
              "ink": "#1f1f1f", "rule": "#9a9a9a"},
    "dark": {"plot_bg": "#1e1e1e", "margin_bg": "#171717",
             "ink": "#ededed", "rule": "#5c5c5c"},
}

THEME_MODES = ("auto", "light", "dark")

DEFAULT_THEME = "dark"

INK = THEMES[DEFAULT_THEME]["ink"]

RULE = THEMES[DEFAULT_THEME]["rule"]

PLOT_BG = THEMES[DEFAULT_THEME]["plot_bg"]

MARGIN_BG = THEMES[DEFAULT_THEME]["margin_bg"]

CONTROL_CSS = """
:host { --label-color: var(--fg, %(ink)s); }
label, .bk-input-group > label { color: var(--fg, %(ink)s); font-weight: 600; }
select, option, input, .bk-input { color: var(--fg, %(ink)s); }
""" % {"ink": INK}


UNITS = (("%", "percent"), ("_W", "watts"), ("_C", "\u00b0C"), ("_GB", "GB"),
         ("_MBs", "MB/s"), ("_MHz", "MHz"), ("kWh", "kWh"))

PCT_RANGE = (0.0, 100.0)


def pct_range():
    from bokeh.models import Range1d
    return Range1d(start=PCT_RANGE[0], end=PCT_RANGE[1])


def auto_range(renderers=None):
    from bokeh.models import DataRange1d
    kwargs = dict(start=0, only_visible=True)
    if renderers is not None:
        kwargs["renderers"] = list(renderers)
    return DataRange1d(**kwargs)


TIME_LABEL = "time"


def unit_of(header: str) -> str:
    for suffix, unit in UNITS:
        if header.endswith(suffix):
            return unit
    return header


def units_label(headers) -> str:
    units = []
    for header in headers:
        unit = unit_of(header)
        if unit not in units:
            units.append(unit)
    return units[0] if len(units) == 1 else ", ".join(headers)


def plots(layout) -> list:
    from bokeh.models import Plot

    out: list = []
    stack = [layout]
    while stack:
        node = stack.pop()
        if isinstance(node, Plot):
            out.append(node)
        for attr in ("children", "child", "tabs"):
            kids = getattr(node, attr, None)
            if kids is None:
                continue
            if isinstance(kids, (list, tuple)):
                for kid in kids:
                    stack.append(kid[0] if isinstance(kid, (list, tuple)) and kid else kid)
            else:
                stack.append(kids)
    return out


def dress(fig) -> None:
    fig.background_fill_color = PLOT_BG
    fig.border_fill_color = MARGIN_BG
    fig.outline_line_color = RULE
    for axis in list(fig.xaxis) + list(fig.yaxis) + list(getattr(fig, "right", [])):
        axis.major_label_text_color = INK
        axis.major_label_text_font_size = "11px"
        axis.axis_label_text_color = INK
        axis.axis_label_text_font_style = "bold"
        axis.axis_label_text_font_size = "12px"
        axis.axis_line_color = RULE
        axis.major_tick_line_color = RULE
        axis.minor_tick_line_color = RULE
    if fig.title is not None:
        fig.title.text_color = INK
    for grid in list(fig.xgrid) + list(fig.ygrid):
        grid.grid_line_color = RULE
        grid.grid_line_alpha = 0.35
    if getattr(fig, "legend", None) is not None:
        for legend in fig.legend:
            legend.label_text_color = INK
            legend.border_line_color = RULE


def control_style():
    from bokeh.models import InlineStyleSheet
    return InlineStyleSheet(css=CONTROL_CSS)


_THEME_JS = """
const MODES = __MODES__;
const KEY = "sgpu-theme";

function stored() {
  try { return window.localStorage.getItem(KEY); } catch (err) { return null; }
}
function remember(mode) {
  try { window.localStorage.setItem(KEY, mode); } catch (err) {}
}
function paint(mode) {
  const dark = mode === "dark" || (mode === "auto" && window.matchMedia
    && window.matchMedia("(prefers-color-scheme: dark)").matches);
  const t = dark ? themes.dark : themes.light;
  for (const fig of figs) {
    fig.background_fill_color = t.plot_bg;
    fig.border_fill_color = t.margin_bg;
    fig.outline_line_color = t.rule;
    if (fig.title) { fig.title.text_color = t.ink; }
    for (const ax of fig.below.concat(fig.left, fig.right, fig.above)) {
      ax.major_label_text_color = t.ink;
      ax.axis_label_text_color = t.ink;
      ax.axis_line_color = t.rule;
      ax.major_tick_line_color = t.rule;
      ax.minor_tick_line_color = t.rule;
    }
    for (const item of fig.center) {
      if (item.grid_line_color !== undefined) { item.grid_line_color = t.rule; }
      if (item.label_text_color !== undefined) {
        item.label_text_color = t.ink;
        item.border_line_color = t.rule;
        item.background_fill_color = t.margin_bg;
      }
    }
  }
  const root = document.documentElement;
  if (mode === "auto") { root.removeAttribute("data-theme"); }
  else { root.setAttribute("data-theme", mode); }
}

if (init) {
  const want = stored();
  const at = want === null ? -1 : MODES.indexOf(want);
  if (at >= 0) { pick.active = at; }
  paint(MODES[pick.active]);
} else {
  const mode = MODES[pick.active];
  remember(mode);
  paint(mode);
}
"""


def theme_picker(figs: Sequence):
    import json

    from bokeh.events import DocumentReady
    from bokeh.models import CustomJS, RadioButtonGroup

    if not figs:
        return None
    pick = RadioButtonGroup(labels=list(THEME_MODES),
                            active=THEME_MODES.index(DEFAULT_THEME),
                            stylesheets=[control_style()])
    code = _THEME_JS.replace("__MODES__", json.dumps(list(THEME_MODES)))
    pick.js_on_change("active", CustomJS(
        args=dict(figs=list(figs), themes=THEMES, pick=pick, init=False), code=code))
    pick.js_on_event(DocumentReady, CustomJS(
        args=dict(figs=list(figs), themes=THEMES, pick=pick, init=True), code=code))
    return pick


def missing() -> str:
    return ("plotting needs bokeh, which the optional report extra of sgpu provides:\n"
            "  install sgpu with its [report] extra, or: pip install 'bokeh>=3.5'\n"
            "Every table-only report works without it: try --show table.")


def available() -> bool:
    return importlib.util.find_spec("bokeh") is not None


def resources():
    from bokeh.resources import Resources
    return Resources(mode="inline", components=["bokeh", "bokeh-widgets"])


def activate(obj) -> None:
    from bokeh.models import BoxZoomTool, WheelZoomTool

    toolbar = getattr(obj, "toolbar", None)
    if toolbar is None:
        return
    drag = _tool_for(toolbar, BoxZoomTool)
    scroll = _tool_for(toolbar, WheelZoomTool)
    if drag is not None:
        toolbar.active_drag = drag
    if scroll is not None:
        toolbar.active_scroll = scroll


def _tool_for(toolbar, kind):
    for tool in toolbar.tools:
        if isinstance(tool, kind):
            return tool
        inner = getattr(tool, "tools", None)
        if inner and any(isinstance(one, kind) for one in inner):
            return tool
    return None


def _stamps_ms(series: Sequence) -> list[int]:
    return [s * 1000 for one in series for s in one.stamps]


def _label(one) -> str:
    if not one.gpu or one.gpu == "?":
        return one.node
    return "%s gpu%s" % (one.node, one.gpu)


_TOGGLE_JS = """
const wanted_nodes = new Set(nodes.value);
const wanted_gpus = new Set(gpus.value);
const wanted_metrics = new Set(metrics.value);
for (let i = 0; i < rends.length; i++) {
  const key = keys[i];
  rends[i].visible = wanted_nodes.has(key[0])
                  && wanted_gpus.has(key[1])
                  && wanted_metrics.has(key[2]);
}
"""

_PRESET_JS = """
const pick = cb_obj.item;
if (pick === "all") { metrics.value = all_metrics; }
else { metrics.value = groups[pick] || []; }
"""


def selector(series: Sequence, palette=()):
    if not series:
        return None, []
    from bokeh.layouts import column, row
    from bokeh.models import (
        ColumnDataSource,
        CustomJS,
        Dropdown,
        HoverTool,
        LinearAxis,
        MultiChoice,
        MultiSelect,
        Range1d,
    )
    from bokeh.plotting import figure

    units: dict[tuple, dict[str, object]] = {}
    for one in series:
        units.setdefault((one.node, one.gpu), {})[one.metric] = one

    metrics = _ordered(one.metric for one in series)
    nodes = _ordered(one.node for one in series)
    gpu_ids = _ordered(one.gpu for one in series)
    by_metric = _colours.series_colours(metrics, palette)
    percents = [m for m in metrics if _is_pct(m)]
    others = [m for m in metrics if not _is_pct(m)]

    stamps = _stamps_ms(series)
    split = bool(percents and others)
    fig = figure(width=DETAIL_WIDTH, height=DETAIL_HEIGHT, x_axis_type="datetime",
                 x_range=Range1d(start=min(stamps), end=max(stamps)) if stamps else None,
                 y_range=pct_range() if percents else auto_range(),
                 tools=DETAIL_TOOLS, toolbar_location="right",
                 title="pick nodes, GPUs and metrics")
    fig.xaxis.axis_label = TIME_LABEL
    fig.yaxis.axis_label = "percent" if percents else units_label(others)
    if split:
        fig.extra_y_ranges = {SECOND_SCALE: auto_range()}
        fig.add_layout(LinearAxis(y_range_name=SECOND_SCALE,
                                  axis_label=units_label(others)), "right")

    opening_unit = next(iter(units))
    opening_metrics = percents or metrics[:1]

    keys: list[list[str]] = []
    rends: list = []
    for (node, gpu), by_name in units.items():
        held = next(iter(by_name.values()))
        data = {"t": [s * 1000 for s in held.stamps]}
        for metric, one in by_name.items():
            data[metric] = list(one.values)
        source = ColumnDataSource(data)
        for metric in metrics:
            if metric not in by_name:
                continue
            extra = ({"y_range_name": SECOND_SCALE}
                     if (split and not _is_pct(metric)) else {})
            renderer = fig.line(
                "t", metric, source=source, line_width=DETAIL_LINE,
                line_color=by_metric[metric],
                visible=((node, gpu) == opening_unit and metric in opening_metrics),
                name="%s   %s" % (_label(one_of(by_name)), metric),
                **extra)
            keys.append([node, gpu, metric])
            rends.append(renderer)

    if split:
        fig.extra_y_ranges[SECOND_SCALE].renderers = [
            rend for key, rend in zip(keys, rends) if not _is_pct(key[2])]
    elif not percents:
        fig.y_range.renderers = list(rends)

    dress(fig)
    hover = fig.select_one(HoverTool)
    if hover is not None:
        hover.tooltips = [("", "$name"), ("value", "$y{0.[0]}")]

    node_pick = MultiChoice(title="nodes", value=[opening_unit[0]], options=list(nodes),
                            width=260, stylesheets=[control_style()])
    gpu_pick = MultiChoice(title="GPUs", value=[opening_unit[1]], options=list(gpu_ids),
                           width=260, stylesheets=[control_style()])
    metric_pick = MultiSelect(title="metrics", value=list(opening_metrics),
                              options=list(metrics),
                              size=min(12, max(4, len(metrics))), width=220,
                              stylesheets=[control_style()])
    toggle = CustomJS(args=dict(rends=rends, keys=keys, nodes=node_pick, gpus=gpu_pick,
                                metrics=metric_pick),
                      code=_TOGGLE_JS)
    for control in (node_pick, gpu_pick, metric_pick):
        control.js_on_change("value", toggle)

    presets = Dropdown(label="metric preset", menu=list(PRESETS), width=180,
                       stylesheets=[control_style()])
    presets.js_on_event(
        _menu_click(),
        CustomJS(args=dict(metrics=metric_pick, all_metrics=list(metrics),
                           groups={"pct": percents,
                                   "gpu": [m for m in metrics if m not in HOST_METRICS],
                                   "host": [m for m in metrics if m in HOST_METRICS]}),
                 code=_PRESET_JS))

    activate(fig)
    return column(row(node_pick, gpu_pick, metric_pick, column(presets)), fig), keys


def one_of(by_name: dict[str, object]):
    return next(iter(by_name.values()))


def _menu_click():
    from bokeh.events import MenuItemClick
    return MenuItemClick


HOST_METRICS = frozenset(("CPU%", "MEM%", "CPU_USER%", "CPU_SYS%", "CACHE%", "MEM_USED%"))


def _ordered(values) -> list[str]:
    out: list[str] = []
    for value in values:
        if value not in out:
            out.append(value)
    return out


def _panel(specs, x_range, title: str, tools: str = TOOLS, legend: bool = False,
           y_label: str = "", percent: bool = False):
    from bokeh.models import ColumnDataSource
    from bokeh.plotting import figure

    fig = figure(width=PANEL_WIDTH, height=PANEL_HEIGHT, x_axis_type="datetime",
                 x_range=x_range, y_range=pct_range() if percent else auto_range(),
                 tools=tools, toolbar_location=None, title=title)
    fig.title.text_font_size = "10pt"
    fig.xaxis.axis_label = TIME_LABEL
    fig.yaxis.axis_label = y_label or None
    dress(fig)
    drew = False
    for label, colour, dash, one in specs:
        if not any(v is not None for v in one.values):
            continue
        source = ColumnDataSource(dict(t=[s * 1000 for s in one.stamps], v=list(one.values)))
        extra = {"legend_label": label} if (legend and label) else {}
        fig.line("t", "v", source=source, line_width=PANEL_LINE, line_color=colour,
                 line_dash=dash, **extra)
        drew = True
    if not drew:
        from bokeh.models import Label
        fig.add_layout(Label(x=0, y=0, x_units="screen", y_units="screen",
                             x_offset=PANEL_WIDTH // 2 - 40, y_offset=PANEL_HEIGHT // 2 - 20,
                             text="no samples", text_font_size="9pt", text_color="#999999"))
    elif legend:
        fig.legend.label_text_font_size = "8pt"
        fig.legend.click_policy = "hide"
        fig.legend.background_fill_alpha = 0.6
    return fig


def per_metric(series: Sequence, palette=()):
    if not series:
        return None
    units = _ordered(_label(one) for one in series)
    by_unit_dash = _colours.series_dashes(units)
    by_metric = _colours.series_colours(_ordered(one.metric for one in series), palette)
    x_range = _shared(series)
    panels = []
    for metric in _ordered(one.metric for one in series):
        specs = [(_label(one), by_metric[metric], by_unit_dash[_label(one)], one)
                 for one in series if one.metric == metric]
        panels.append(_panel(specs, x_range, metric, legend=len(specs) > 1,
                             y_label=unit_of(metric), percent=_is_pct(metric)))
    return _packed(panels)


def overlay(series: Sequence, palette=()):
    shown = [one for one in series if _is_pct(one.metric)]
    if not shown:
        return None
    metrics = _ordered(one.metric for one in shown)
    by_metric = _colours.series_colours(metrics, palette)
    x_range = _shared(shown)
    panels = []
    for unit in _ordered(_label(one) for one in shown):
        specs = [(one.metric, by_metric[one.metric], "solid", one)
                 for one in shown if _label(one) == unit]
        panels.append(_panel(specs, x_range, unit, legend=True, y_label="percent",
                             percent=True))
    return _packed(panels)


def dropped_from_overlay(series: Sequence) -> list[str]:
    return _ordered(one.metric for one in series if not _is_pct(one.metric))


def _is_pct(header: str) -> bool:
    from sgpu.scope.plot import is_pct
    return is_pct(header)


def _shared(series: Sequence):
    from bokeh.models import Range1d
    stamps = _stamps_ms(series)
    return Range1d(start=min(stamps), end=max(stamps)) if stamps else None


def _packed(panels: list):
    from bokeh.layouts import gridplot
    rows: list[list] = [panels[i:i + COLUMNS] for i in range(0, len(panels), COLUMNS)]
    grid = gridplot(rows, toolbar_location="right", merge_tools=True)
    activate(grid)
    return grid
