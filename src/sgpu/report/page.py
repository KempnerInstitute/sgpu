import html
import time

from .. import _whole
from . import colours as _colours
from .figures import DEFAULT_THEME, FOCUS_CARD_PAD
from .settings import MissingBokeh

_DARK_TOKENS = ("--fg:#e8e8e8; --bg:#161616; --line:#3a3a3a; --muted:#9a9a9a; "
                "--head:#222222;")

_DARK_BANDS = (".a30{color:#808080} .a31{color:#e74c3c} .a32{color:#2ecc71} "
               ".a33{color:#f1c40f} .a34{color:#5dade2} .a35{color:#bb8fce} "
               ".a36{color:#48c9b0} .a37{color:#e8e8e8} .a90{color:#909090} "
               ".a91{color:#ff7b6b} .a92{color:#58d68d} .a93{color:#f7dc6f} "
               ".a94{color:#85c1e9} .a95{color:#d2b4de} .a96{color:#76d7c4} "
               ".a97{color:#ffffff}")

_DARK_CARD = "{ .focus { background:#1d1d1d; box-shadow:none; border-color:#454545; } }"

STYLE = """
:root { --fg:#1a1a1a; --bg:#ffffff; --line:#c4c4c4; --muted:#4a4a4a; --head:#f0f0f0; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { __DARK__ } }
:root[data-theme="dark"] { __DARK__ }
body { margin:0; padding:24px 28px; background:var(--bg); color:var(--fg);
       font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }
h1 { font-size:17px; margin:0 0 4px; font-weight:600; }
h2 { font-size:14px; margin:28px 0 8px; font-weight:600;
     border-bottom:1px solid var(--line); padding-bottom:4px; }
.context { color:var(--muted); margin:0 0 18px; }
.context div { white-space:pre-wrap; }
table { border-collapse:collapse; font-size:12px; }
th,td { padding:3px 9px; text-align:right; border-bottom:1px solid var(--line);
        white-space:nowrap; }
th { background:var(--head); text-align:right; position:sticky; top:0; font-weight:600; }
td:first-child,th:first-child { text-align:left; }
.scroll { max-height:60vh; overflow:auto; border:1px solid var(--line); }
.note { color:var(--muted); margin:8px 0 0; }
footer { margin-top:36px; padding-top:10px; border-top:1px solid var(--line);
         color:var(--muted); font-size:12px; }
footer div { margin:2px 0; white-space:pre-wrap; }

.focus { border:1px solid var(--line); border-radius:5px; padding:2px __PAD__px 14px;
         margin:22px 0 10px; box-shadow:0 1px 5px rgba(0,0,0,0.11); }
.focus h2 { font-size:15px; border-bottom:none; margin:14px 0 6px; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) __CARD__ }
:root[data-theme="dark"] __CARD__

.theme { display:flex; justify-content:flex-end; margin:-6px 0 4px; }
h2.context { font-size:12.5px; font-weight:600; color:var(--muted); margin:26px 0 6px;
             text-transform:uppercase; letter-spacing:0.04em; }

pre.scope { font:12px/1.35 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
            margin:0; padding:10px 12px; overflow-x:auto; border:1px solid var(--line);
            background:var(--head); }

.a30{color:#000000} .a31{color:#b02a1c} .a32{color:#186c3b} .a33{color:#7a6208}
.a34{color:#1a5480} .a35{color:#7a349c} .a36{color:#0e6673} .a37{color:#6b6b6b}
.a90{color:#5f5f5f} .a91{color:#c0392b} .a92{color:#1a7a42} .a93{color:#8a6d09}
.a94{color:#256d9e} .a95{color:#8e4bab} .a96{color:#127f8f} .a97{color:#767676}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { __BANDS__ } }
:root[data-theme="dark"] { __BANDS__ }
"""


STYLE = (STYLE.replace("__DARK__", _DARK_TOKENS)
              .replace("__BANDS__", _DARK_BANDS)
              .replace("__CARD__", _DARK_CARD)
              .replace("__PAD__", str(FOCUS_CARD_PAD)))


FOCUS = "focus"
CONTEXT = "context"


def _esc(value) -> str:
    return html.escape("" if value is None else str(value))


def _opening(params: str) -> str:
    codes = [c for c in params.split(";") if c]
    if len(codes) >= 3 and codes[0] == "38" and codes[1] == "5" and _whole.is_digits(codes[2]):
        number = int(codes[2])
        named = _colours.named_class(number)
        if named:
            return "<span class='%s'>" % named
        colour = _colours.cube_colour(number)
        return "<span style='color:%s'>" % colour if colour else ""
    for code in codes:
        if _whole.is_digits(code) and int(code) in _colours.ANSI_NAMED:
            return "<span class='a%s'>" % code
    return ""


def ansi_to_html(text: str) -> str:
    from sgpu.scope.report import _ESC_RE

    out: list[str] = []
    position = 0
    open_span = False
    for match in _ESC_RE.finditer(text):
        out.append(_esc(text[position:match.start()]))
        position = match.end()
        opening = _opening(match.group(0)[2:-1])
        if open_span:
            out.append("</span>")
            open_span = False
        if opening:
            out.append(opening)
            open_span = True
    out.append(_esc(text[position:]))
    if open_span:
        out.append("</span>")
    return "".join(out)


def averaged_block(measurement) -> str:
    if not measurement.averaged_jobs:
        return "<p class='note'>No jobs matched.</p>"
    if not measurement.averaged_text.strip():
        return ("<p class='note'>%d job(s) matched, but this --show renders none of the "
                "averaged view for them: --show plot draws the efficiency bars alone, and "
                "these jobs have no gradeable column. Try --show both.</p>"
                % measurement.averaged_jobs)
    return "<pre class='scope'>%s</pre>" % ansi_to_html(measurement.averaged_text)


def stats_block(measurement) -> str:
    if not measurement.stats_text.strip():
        return "<p class='note'>No samples in the selected window.</p>"
    return "<pre class='scope'>%s</pre>" % ansi_to_html(measurement.stats_text)


def _series_figures(measurement, grid: bool):
    from . import figures as _figures

    if not _figures.available():
        raise MissingBokeh(_figures.missing())
    palette = measurement.palette
    out = []
    notes = []

    layout, _keys = _figures.selector(measurement.series, palette)
    if layout is not None:
        out.append(("Series", layout, FOCUS))
        notes.append(
            "Choose nodes, GPUs and metrics above the chart; the preset button fills the "
            "metric list. Drag to zoom into a region, scroll to zoom, and pan or reset from "
            "the toolbar. Anything that is not a percentage is drawn against the right-hand "
            "axis, so watts cannot flatten the rest.")

    if grid:
        panels = _figures.per_metric(measurement.series, palette)
        if panels is not None:
            out.append(("Every metric: one panel each, GPUs by line pattern",
                        panels, CONTEXT))
        overlaid = _figures.overlay(measurement.series, palette)
        if overlaid is not None:
            out.append(("Every GPU: its metrics overlaid", overlaid, CONTEXT))
        dropped = _figures.dropped_from_overlay(measurement.series)
        if dropped:
            notes.append(
                "The overlay shows percentages only, so %s %s left to the per-metric panels "
                "above: watts cannot share an axis with percentages."
                % (", ".join(dropped), "is" if len(dropped) == 1 else "are"))
    return out, " ".join(notes)


def build(measurement, data: str, show: str, title: str,
          panel_note: str = "", grid: bool = True) -> str:
    want_table = show in ("table", "both")
    want_plot = show in ("plot", "both")
    want_avg = data in ("averaged", "full")
    want_series = data in ("series", "full")

    script = ""
    figures: list = []
    figure_note = ""
    if want_plot and want_series and measurement.series:
        figures, figure_note = _series_figures(measurement, grid)

    picker_div = ""
    if figures:
        from bokeh.embed import components

        from . import figures as _figures
        drawn = [obj for _label, obj, _kind in figures]
        picker = _figures.theme_picker(
            [plot for obj in drawn for plot in _figures.plots(obj)])
        emitted = ([picker] if picker is not None else []) + drawn
        script, divs = components(emitted)
        if picker is not None:
            picker_div, divs = divs[0], divs[1:]
        resources = _figures.resources()
        head_js = "\n".join("<script>%s</script>" % js for js in resources.js_raw)
        head_css = "\n".join("<style>%s</style>" % css for css in resources.css_raw)
    else:
        head_js = head_css = ""
        divs = ()

    blocks: list[str] = []
    if picker_div:
        blocks.append("<div class='theme'>%s</div>" % picker_div)
    if want_avg:
        blocks.append("<h2>Time-averaged</h2>" + averaged_block(measurement))
    for (label, _obj, kind), div in zip(figures, divs):
        focused = kind == FOCUS
        part = ["<h2%s>%s</h2>" % ("" if focused else " class='context'", _esc(label))]
        if figure_note:
            part.append("<p class='note'>%s</p>" % _esc(figure_note))
            figure_note = ""
        part.append(div)
        if panel_note:
            part.append("<p class='note'>%s</p>" % _esc(panel_note))
            panel_note = ""
        blocks.append("<section class='focus'>%s</section>" % "".join(part) if focused
                      else "".join(part))
    if want_series and want_table:
        blocks.append("<h2>min / mean / max / last</h2>" + stats_block(measurement))

    context = "".join("<div>%s %s</div>" % (_esc(k), _esc(v))
                      for k, v in (measurement.context or ()))
    footer = "".join(
        "<div>%s</div>" % _esc(line) for line in (
            "Window: " + measurement.slice_note,
            ("Source: " + measurement.source_note) if measurement.source_note else "",
            measurement.store_note,
            "Generated " + time.strftime("%Y-%m-%d %H:%M:%S %Z",
                                         time.localtime(measurement.fetched_at)),
        ) if line)

    return ("<!doctype html>\n<html data-theme='%s'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            "<title>%s</title><style>%s</style>%s%s</head><body>"
            "<h1>%s</h1><div class='context'>%s</div>%s"
            "<footer>%s</footer>%s</body></html>\n"
            % (DEFAULT_THEME, _esc(title), STYLE, head_css, head_js,
               _esc(title), context, "".join(blocks), footer, script))
