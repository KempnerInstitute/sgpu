import pathlib
import re
import time

import pytest

from sgpu.report import collect, page, settings
from tests.digits import isdigit_spellings
from tests.extras import needs_bokeh

RENDERED = (
    "JOBID  GPU%\n"
    "-----------\n"
    "1      \033[31m8\033[0m\n"
    "\n2. Average efficiency  (filled = used, grey = idle)\n"
    "   GPU%   37%  \u2588\u2588\u2588\u2591\u2591\u2591\n")


STATS = ("Per GPU\n-------\n"
         "  NODE:GPU  METRIC  N  MIN   MEAN            MAX   LAST\n"
         "  n1:0      GPU%    3  1.0   \033[32m18.0\033[0m  50.0  3.0\n")


def _measurement(averaged_text="", series=(), **kw):
    from sgpu.scope import config
    base = dict(averaged_text=averaged_text,
                averaged_jobs=1 if averaged_text else 0, series=list(series),
                stats_text=STATS if series else "",
                palette=config.load_config(None).plot.palette,
                context=[("User:", "alice")], source_note="GPU% <- dcgm",
                store_note="Store: all 1 GPU job(s) from the archive",
                slice_note="every sample collected", fetched_at=int(time.time()))
    base.update(kw)
    return collect.Measurement(**base)


def _series(metric="GPU%", values=(1.0, 2.0, 3.0), jobid="1", gpu="0"):
    return collect.Series(jobid=jobid, node="n1", gpu=gpu, model="H100", metric=metric,
                          stamps=[1000, 1060, 1120], values=list(values))


@needs_bokeh
def test_a_page_with_figures_fetches_nothing_when_opened():
    html = page.build(_measurement(RENDERED, series=[_series()]),
                      data="full", show="both", title="t")
    followed = re.findall(r'<(?:script|link|img|iframe)[^>]+(?:src|href)="(https?://[^"]+)"',
                          html)
    assert followed == [], followed
    for block in re.findall(r"<style>(.*?)</style>", html, re.S):
        assert not re.search(r"url\(\s*[\"']?https?://", block), block[:200]


@needs_bokeh
def test_the_bundle_is_embedded_once_not_once_per_figure():
    series = [_series(metric="M%d" % i) for i in range(12)]
    html = page.build(_measurement(RENDERED, series=series),
                      data="series", show="plot", title="t")
    assert html.count("Bokeh.require") <= 1
    assert len(re.findall(r"var Bokeh =", html)) <= 1


def test_a_table_only_page_carries_no_javascript_at_all():
    html = page.build(_measurement(RENDERED), data="averaged", show="table", title="t")
    assert "<script" not in html
    assert len(html) < 20000, "a table-only page grew a bundle"


def test_the_averaged_half_needs_no_bokeh_even_when_a_plot_was_asked_for(monkeypatch):
    from sgpu.report import figures
    monkeypatch.setattr(figures, "available", lambda: False)
    html = page.build(_measurement(RENDERED), data="averaged", show="plot", title="t")
    assert "<script" not in html


def test_scopes_own_block_reaches_the_page_with_its_colour_and_its_bars():
    html = page.build(_measurement(RENDERED), data="averaged", show="both", title="t")
    assert "\033[" not in html, "a raw escape leaked into the page"
    assert "<span class='a31'>8</span>" in html
    assert "\u2588" in html, "the bars did not survive"


def test_every_colour_a_config_can_choose_survives_the_trip():
    from sgpu.scope.config import Palette, _sgr, valid_colour

    for name in ("black", "red", "green", "yellow", "blue", "magenta", "cyan", "white",
                 "bright_black", "bright_red", "bright_green", "bright_yellow",
                 "bright_blue", "bright_magenta", "bright_cyan", "bright_white"):
        assert valid_colour(name)
        got = page.ansi_to_html("%sx\033[0m" % _sgr(name))
        assert got.startswith("<span class='a"), (name, got)
        assert got.endswith("x</span>"), (name, got)

    assert page.ansi_to_html("%sx\033[0m" % _sgr("color(129)")) == \
        "<span style='color:#af00ff'>x</span>"
    assert page.ansi_to_html("%sx\033[0m" % _sgr("color(3)")) == \
        "<span class='a33'>x</span>"
    assert page.ansi_to_html("%sx\033[0m" % _sgr("color(240)")) == \
        "<span style='color:#585858'>x</span>"
    painted = Palette(colors={"good": "cyan"}).sgr()["good"]
    assert "<span class='a36'>" in page.ansi_to_html(painted + "ok\033[0m")


@pytest.mark.parametrize("params", ["38;5;" + code for code in isdigit_spellings("129")]
                         + isdigit_spellings("31"), ids=ascii)
def test_a_colour_code_in_digits_other_than_ascii_opens_no_span(params):
    assert page._opening(params) == ""


def test_the_text_is_escaped_before_any_span_goes_in():
    got = page.ansi_to_html("\033[31m<script>alert(1)</script>\033[0m")
    assert "<script>" not in got
    assert "&lt;script&gt;" in got
    assert got.startswith("<span class='a31'>")


def test_an_unterminated_escape_does_not_leak_a_span():
    got = page.ansi_to_html("\033[31mred and then nothing closes it")
    assert got.count("<span") == 1 and got.count("</span>") == 1
    assert got.endswith("</span>")


def test_a_colour_that_paints_nothing_opens_no_span():
    assert page.ansi_to_html("\033[1mbold\033[0m") == "bold"
    assert page.ansi_to_html("plain") == "plain"
    assert page.ansi_to_html("\033[mreset first") == "reset first"


def test_a_table_only_averaged_page_carries_no_bars():
    table_only = "JOBID  GPU%\n1      \033[32m37\033[0m\n"
    html = page.build(_measurement(table_only), data="averaged", show="table", title="t")
    assert "\u2588" not in html


def test_an_empty_selection_says_so_rather_than_drawing_nothing():
    html = page.build(_measurement(), data="full", show="both", title="t")
    assert "No jobs matched" in html


def test_jobs_that_matched_but_rendered_nothing_are_not_reported_as_none():
    m = _measurement("", averaged_jobs=7)
    html = page.build(m, data="averaged", show="plot", title="t")
    assert "No jobs matched" not in html
    assert "7 job(s) matched" in html
    assert "--show both" in html, "the sentence must say what to do instead"


def test_the_footer_carries_the_window_the_source_and_the_archives_share():
    html = page.build(_measurement(RENDERED), data="averaged", show="table", title="t")
    assert "every sample collected" in html
    assert "Source: GPU% &lt;- dcgm" in html
    assert "GPU% <- dcgm" not in html
    assert "from the archive" in html


def test_the_series_table_is_the_stats_not_the_samples():
    html = page.build(_measurement(series=[_series()]), data="series", show="table", title="t")
    assert "min / mean / max / last" in html
    assert "MEAN" in html and "NODE:GPU" in html
    assert "<tbody>" not in html, "a per-sample table came back"


@needs_bokeh
def test_the_focused_view_is_one_panel_with_controls():
    series = [_series(metric="M%d" % i) for i in range(8)]
    html = page.build(_measurement(series=series), data="series", show="plot", title="t",
                      grid=False)
    assert len(re.findall(r'"name":"Figure"', html)) == 1
    assert html.count('"name":"GlyphRenderer"') == 8, "a renderer per series"
    for widget in ("MultiChoice", "MultiSelect", "Dropdown"):
        assert '"name":"%s"' % widget in html, widget


@needs_bokeh
def test_the_page_never_looks_a_model_up_by_name():
    from bokeh.embed import components

    from sgpu.report import figures

    layout, _keys = figures.selector([_series()], _measurement().palette)
    script, _div = components(layout)
    assert "get_model_by_name" not in script
    assert "Bokeh.documents" not in script

    html = page.build(_measurement(series=[_series()]), data="series", show="plot", title="t")
    assert "could not be connected" not in html


@needs_bokeh
def test_the_grid_flag_ADDS_the_whole_job_below_the_focused_panel():
    series = [_series(metric=m, gpu=g) for g in ("0", "1") for m in ("GPU%", "GMEM%")]
    html = page.build(_measurement(series=series), data="series", show="plot", title="t",
                      grid=True)
    assert '"name":"MultiSelect"' in html, "the focused panel's controls went missing"
    assert len(re.findall(r'"name":"Figure"', html)) == 5
    assert html.index("Series</h2>") < html.index("Every GPU")


@needs_bokeh
def test_the_grid_ships_by_default_and_no_grid_removes_it():
    series = [_series(metric=m, gpu=g) for g in ("0", "1") for m in ("GPU%", "GMEM%")]
    default = page.build(_measurement(series=series), data="series", show="plot", title="t")
    assert "Every metric" in default
    assert len(re.findall(r'"name":"Figure"', default)) == 5

    without = page.build(_measurement(series=series), data="series", show="plot", title="t",
                         grid=False)
    assert "Every metric" not in without
    assert len(re.findall(r'"name":"Figure"', without)) == 1
    assert len(without) < len(default), "--no-grid did not make a smaller page"


@needs_bokeh
def test_the_overlay_says_which_columns_it_could_not_carry():
    series = [_series(metric="GPU%"),
              collect.Series(jobid="1", node="n1", gpu="0", model="H100", metric="POWER_W",
                             stamps=[1000, 1060, 1120], values=[300.0, 410.0, 350.0])]
    html = page.build(_measurement(series=series), data="series", show="plot", title="t",
                      grid=True)
    assert "POWER_W" in html and "percentages only" in html


def test_asking_for_a_plot_without_bokeh_is_a_sentence_not_a_traceback(monkeypatch):
    from sgpu.report import figures
    monkeypatch.setattr(figures, "available", lambda: False)
    with pytest.raises(settings.MissingBokeh) as caught:
        page.build(_measurement(RENDERED, series=[_series()]),
                   data="full", show="plot", title="t")
    message = str(caught.value)
    assert "bokeh" in message and "--show table" in message


@needs_bokeh
def test_the_page_is_one_well_formed_document():
    html = page.build(_measurement(RENDERED, series=[_series()]),
                      data="full", show="both", title="a title")
    assert html.startswith("<!doctype html>")
    assert html.rstrip().endswith("</html>")
    outside = re.sub(r"<script>.*?</script>", "", html, flags=re.S)
    assert outside.count("</body>") == 1 and outside.count("</html>") == 1
    assert "<title>a title</title>" in html


def test_a_title_is_escaped():
    html = page.build(_measurement(), data="averaged", show="table",
                      title="<script>alert(1)</script>")
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


@needs_bokeh
def test_the_focused_chart_is_framed_and_the_grid_is_not():
    series = [_series(metric=m, gpu=g) for g in ("0", "1") for m in ("GPU%", "GMEM%")]
    html = page.build(_measurement(series=series), data="series", show="plot", title="t",
                      grid=True)
    assert html.count("<section class='focus'>") == 1
    assert "<h2>Series</h2>" in html
    assert html.count("<h2 class='context'>") == 2
    assert html.index("</section>") < html.index("Every GPU")


@needs_bokeh
def test_the_role_is_carried_rather_than_inferred_from_position():
    from sgpu.report import page as _page

    series = [_series(metric="POWER_W", values=(300.0, 410.0, 350.0))]
    figs, _note = _page._series_figures(_measurement(series=series), grid=True)
    kinds = [kind for _label, _obj, kind in figs]
    assert kinds and kinds[0] == _page.FOCUS
    assert set(kinds[1:]) <= {_page.CONTEXT}


@needs_bokeh
def test_the_per_metric_panels_sit_between_the_focus_and_the_overlay():
    series = [_series(metric=m, gpu=g) for g in ("0", "1") for m in ("GPU%", "GMEM%")]
    html = page.build(_measurement(series=series), data="series", show="plot", title="t",
                      grid=True)
    assert html.index("Series</h2>") < html.index("Every metric") < html.index("Every GPU")


@needs_bokeh
def test_the_dropped_metric_note_points_the_way_the_page_is_ordered():
    series = ([_series(metric=m, gpu="0") for m in ("GPU%", "GMEM%")]
              + [_series(metric="POWER_W", gpu="0")])
    html = page.build(_measurement(series=series), data="series", show="plot", title="t",
                      grid=True)
    assert "left to the per-metric panels above" in html
    assert "panels below" not in html


@needs_bokeh
def test_the_page_opens_in_the_theme_its_charts_were_built_in():
    from sgpu.report import figures
    html = page.build(_measurement(series=[_series()]), data="series", show="plot",
                      title="t")
    assert "<html data-theme='%s'>" % figures.DEFAULT_THEME in html
    assert ':root[data-theme="%s"]' % figures.DEFAULT_THEME in page.STYLE


def test_the_theme_and_the_padding_are_imported_not_repeated():
    from sgpu.report import figures
    assert page.DEFAULT_THEME is figures.DEFAULT_THEME
    assert page.FOCUS_CARD_PAD is figures.FOCUS_CARD_PAD
    source = pathlib.Path(page.__file__).read_text()
    assert "except Exception" not in source, "a fallback that cannot run is a copy that can drift"
