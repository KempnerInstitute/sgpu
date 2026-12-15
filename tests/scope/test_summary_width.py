import io
import os
import re
import shutil

import pytest

from sgpu.scope import report
from sgpu.scope.config import LEGEND_FULL, LEGEND_OFF, LEGEND_SHORT
from sgpu.scope.report import RenderOptions, SummaryRenderer
from sgpu.scope.rows import build_rows

from .conftest import FakeTty
from .test_report import CTX, _gpu_job


@pytest.fixture
def at_width(monkeypatch):
    monkeypatch.delenv("COLUMNS", raising=False)

    def render(cols, jobs=12, **kw):
        if cols is not None:
            monkeypatch.setattr(shutil, "get_terminal_size",
                                lambda fallback=(80, 24): os.terminal_size((cols, 24)))
        out = FakeTty() if cols is not None else io.StringIO()
        records = {str(i): _gpu_job(str(i), {"0": float(i * 7 % 100)})
                   for i in range(1, jobs + 1)}
        kw.setdefault("header", True)
        renderer = SummaryRenderer(CTX, RenderOptions(view="all", **kw), out)
        renderer.add(build_rows(list(records), records, {}))
        renderer.finish()
        return [report._ESC_RE.sub("", ln).rstrip()
                for ln in out.getvalue().splitlines()]

    return render


def _sections(lines):
    marks = [i for i, ln in enumerate(lines) if re.match(r"^\d+\. ", ln)]
    return [lines[a:(marks[k + 1] if k + 1 < len(marks) else len(lines))]
            for k, a in enumerate(marks)]


def _section(lines, title):
    found = _sections(lines)
    for section in found:
        if section[0].split(". ", 1)[1].startswith(title):
            return section
    raise AssertionError("no %r section in %r" % (title, [s[0] for s in found]))


def _table(section):
    start = next(i for i, ln in enumerate(section) if ln.startswith("METRIC"))
    return [ln for ln in section[start:] if ln and not ln[:1].isspace()]


def test_the_pooled_row_is_not_in_the_summary_and_does_not_rule_it(at_width):
    lines = at_width(80)
    first = _section(lines, "Summary by metric")
    assert not any(ln.startswith("Used") for ln in first), \
        "the pooled row is still inside Summary by metric"
    used = [ln for ln in lines if ln.startswith("Used")]
    assert len(used) == 1, used
    assert lines.index(used[0]) < lines.index(first[0])
    assert not used[0][:1].isspace()
    metric_header = next(ln for ln in first if ln.startswith("METRIC"))
    assert len(used[0]) > len(metric_header), \
        "the footer was re-rendered in the summary's narrow columns"


def test_the_section_rule_no_longer_spans_the_job_table(at_width):
    lines = at_width(80)
    rule = _section(lines, "Summary by metric")[1]
    assert set(rule) == {"-"}
    job_header = next(ln for ln in lines if ln.startswith("JOBID"))
    assert len(rule) < len(job_header), \
        "the summary is still ruled to the job table's width"
    assert len(rule) <= 80


@pytest.mark.parametrize("cols", [60, 80, 100])
def test_every_summary_line_fits_the_terminal(at_width, cols):
    lines = at_width(cols)
    for section in _sections(lines):
        for line in section:
            assert len(line) <= cols, "%r is %d wide at %d columns" % (line, len(line), cols)


def test_a_wide_terminal_is_capped_rather_than_sprawling(at_width):
    lines = at_width(240)
    for section in _sections(lines):
        assert max(len(ln) for ln in section) <= SummaryRenderer.LEGEND_WIDTH


def test_a_pipe_does_not_move_with_the_terminal(at_width, monkeypatch):
    piped = at_width(None, jobs=2)
    for cols in (40, 80, 200):
        monkeypatch.setenv("COLUMNS", str(cols))
        assert at_width(None, jobs=2) == piped, \
            "redirected output changed with COLUMNS=%d" % cols


def test_a_terminal_that_cannot_say_its_size_gets_the_default(at_width):
    lines = at_width(0)
    first = _section(lines, "Summary by metric")
    header = next(ln for ln in first if ln.startswith("METRIC"))
    assert "BANDS" in header
    assert any("░" in ln or "█" in ln or "▒" in ln for ln in _table(first)), \
        "the band bar was dropped on a terminal that reported no width"
    assert max(len(ln) for ln in first) <= SummaryRenderer.LEGEND_WIDTH


def test_the_band_bar_shrinks_to_fit_rather_than_wrapping(at_width):
    wide = _table(_section(at_width(200, jobs=60), "Summary by metric"))
    narrow = _table(_section(at_width(60, jobs=60), "Summary by metric"))
    def glyphs(rows):
        return [sum(ln.count(g) for g in "░▒█") for ln in rows[1:]]
    assert min(glyphs(wide)) > 0 and min(glyphs(narrow)) > 0
    assert max(glyphs(narrow)) < max(glyphs(wide)), "the bar did not shrink"


def test_the_bands_header_goes_when_the_bar_will_not_fit(at_width):
    lines = at_width(SummaryRenderer.MIN_LAYOUT)
    first = _section(lines, "Summary by metric")
    header = next(ln for ln in first if ln.startswith("METRIC"))
    if "BANDS" not in header:
        assert not any("░" in ln or "█" in ln for ln in _table(first)), \
            "the BANDS header was dropped but bars were still drawn"
    else:
        assert any("░" in ln or "█" in ln for ln in _table(first)), \
            "the BANDS header was kept over an empty column"


def test_the_legend_is_short_by_default_and_sits_below_the_table(at_width):
    first = _section(at_width(80), "Summary by metric")
    header = next(i for i, ln in enumerate(first) if ln.startswith("METRIC"))
    note = [ln for ln in first[header:] if ln[:1].isspace()]
    assert note, "the short note is missing"
    assert "--explain" in " ".join(note)
    firstnote = first.index(note[0])
    assert all(not ln[:1].isspace() for ln in first[header:firstnote])
    assert "GOOD/OK/BAD sum to it" not in " ".join(note)


def test_explain_restores_the_full_legend(at_width):
    text = " ".join(at_width(80, legend=LEGEND_FULL))
    for sentence in ("GOOD/OK/BAD sum to it", "USED is the resource-time",
                     "the counts locate the waste"):
        assert sentence in text, sentence
    assert "--explain" not in text, "the pointer is still shown after it was followed"


def test_the_legend_can_be_turned_off_without_losing_the_headings(at_width):
    first = _section(at_width(80, legend=LEGEND_OFF), "Summary by metric")
    assert first[0].endswith("Summary by metric")
    assert any(ln.startswith("METRIC") for ln in first)
    assert not any(ln[:1].isspace() for ln in first if ln), "prose survived legend=off"


def test_noheader_still_drops_the_legend_whatever_the_mode(at_width):
    for mode in (LEGEND_SHORT, LEGEND_FULL):
        lines = at_width(80, legend=mode, header=False)
        text = " ".join(lines)
        assert "--explain" not in text and "Averaged over" not in text
        assert "Not averaged over" not in text
        assert "█" in text or "░" in text, "the data went with the furniture"
