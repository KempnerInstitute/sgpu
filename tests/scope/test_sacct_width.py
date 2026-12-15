import pytest

from sgpu.scope import select, slurm

WEEK = 7 * 86400


def _spans(monkeypatch, **request_kw):
    seen = []

    def capture(cmd, timeout, what, **kw):
        start = end = None
        for index, token in enumerate(cmd):
            if token == "-S":
                start = cmd[index + 1]
            elif token == "-E":
                end = cmd[index + 1]
        if start and end:
            seen.append((start, end))
        return ""

    monkeypatch.setattr(slurm, "run_capture", capture)
    request = select.Request(mode=select.FINISHED, **request_kw)
    selection = select.sacct_selection(request)
    if selection.jobids:
        slurm.fetch(list(selection.jobids), None)
    elif select._walks_back(selection):
        slurm.select_jobs(selection, None)
    else:
        list(slurm.fetch_window(selection, None))
    return seen


def _widest(spans):
    widths = []
    for start, end in spans:
        first, last = slurm.epoch(start), slurm.epoch(end)
        widths.append(None if (first is None or last is None) else last - first)
    return widths


@pytest.mark.parametrize("label,kw", [
    ("no window at all", {}),
    ("-D 1", {"days": 1}),
    ("-D 7", {"days": 7}),
    ("-D 30", {"days": 30}),
    ("-D 60", {"days": 60}),
    ("-D 180", {"days": 180}),
    ("bare -S and -E", {"starttime": "2026-06-01", "endtime": "2026-08-01"}),
    ("bare -S alone", {"starttime": "2026-06-01"}),
    ("full stamps", {"starttime": "2026-06-01T00:00:00",
                     "endtime": "2026-08-01T00:00:00"}),
    ("-N 20", {"lastn": 20}),
    ("-N 20 -D 60", {"days": 60, "lastn": 20}),
    ("-a -D 60", {"days": 60, "all_users": True}),
])
def test_no_sacct_query_is_wider_than_a_week(monkeypatch, label, kw):
    spans = _spans(monkeypatch, **kw)
    assert spans, "%s issued no sacct query, so this proves nothing" % label
    widths = _widest(spans)
    unmeasurable = [s for s, w in zip(spans, widths) if w is None]
    assert not unmeasurable, (
        "%s sent a range nothing could cut, so its width is whatever was typed: %r"
        % (label, unmeasurable[0]))
    worst = max(widths)
    assert worst <= WEEK, (
        "%s asked slurmdbd for %.1f days at once; the cap is 7" % (label, worst / 86400))
