import contextlib
import io
import os
import sys

import pytest

from sgpu.scope import limits


class FakeStream:
    def __init__(self, tty=True):
        self.tty = tty
        self.writes = []

    def isatty(self):
        return self.tty

    def write(self, text):
        self.writes.append(text)
        return len(text)

    def flush(self):
        pass


@pytest.mark.parametrize("seconds", [0, -1])
def test_unlimited_time_never_expires(seconds):
    now = [0.0]
    limit = limits.TimeLimit(seconds, clock=lambda: now[0])
    now[0] = 1000.0
    assert limit.left() is None
    assert not limit.expired()
    assert limit.cap(60) == 60


def test_time_limit_caps_timeouts_and_reports_omissions():
    now = [0.0]
    limit = limits.TimeLimit(10, clock=lambda: now[0])
    assert limit.left() == 10
    assert not limit.expired()
    now[0] = 4.0
    assert limit.left() == 6
    assert limit.cap(60) == 6
    assert limit.cap(3) == 3
    now[0] = 10.0
    assert limit.left() == 0
    assert limit.expired()
    assert limit.cap(60) == 0.001
    assert not limit.stopped
    limit.leave_out(2)
    assert limit.not_measured == 2
    assert limit.stopped


def test_unread_slices_stop_an_expired_report():
    now = [0.0]
    limit = limits.TimeLimit(1, clock=lambda: now[0])
    limit.unread_slices = 2
    assert not limit.stopped
    now[0] = 2.0
    assert limit.stopped


@pytest.mark.parametrize("seconds,expected", [(45, "45s"), (65, "1m05s"), (600, "10m"),
                                              (3600, "1h"), (3720, "1h02m")])
def test_format_span(seconds, expected):
    assert limits.format_span(seconds) == expected


def test_progress_is_silent_on_a_non_tty():
    stream = io.StringIO()
    progress = limits.Progress(stream, 600, clock=lambda: 0.0)
    progress.update("reading Slurm", measured=3, total=10)
    progress.clear()
    assert stream.getvalue() == ""


def test_progress_draws_throttles_and_clears(monkeypatch):
    monkeypatch.setattr(limits.shutil, "get_terminal_size",
                        lambda *args: os.terminal_size((120, 24)))
    now = [0.0]
    stream = FakeStream()
    progress = limits.Progress(stream, 600, clock=lambda: now[0])
    progress.clear()
    assert stream.writes == []
    progress.update("reading Slurm", measured=3, total=10)
    assert stream.writes == [
        "\rsgpu scope: reading Slurm; 3 job(s) measured of 10; 0s of 10m\x1b[K"]
    now[0] = 0.1
    progress.update("measuring", measured=2)
    assert len(stream.writes) == 1
    now[0] = 0.26
    progress.update()
    assert stream.writes[-1] == "\rsgpu scope: measuring; 5 job(s) measured of 10; 0s of 10m\x1b[K"
    progress.clear()
    progress.clear()
    assert stream.writes[-1] == "\r\x1b[K"
    assert len(stream.writes) == 3


def test_a_note_written_under_the_progress_line_starts_on_a_clean_line():
    stream = FakeStream()
    progress = limits.Progress(stream, clock=lambda: 0.0)
    progress.update()
    wrapped = limits._ClearingStream(stream, progress)
    assert wrapped.write("note\n") == len("note\n")
    assert stream.writes[1:] == ["\r\x1b[K", "note\n"]
    assert wrapped.isatty()


@pytest.mark.parametrize("tty", [False, True])
@pytest.mark.parametrize("raises", [False, True])
def test_report_limits_restores_the_streams_and_the_limit(monkeypatch, tty, raises):
    stdout = FakeStream(True)
    stderr = FakeStream(tty)
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)
    expectation = pytest.raises(RuntimeError) if raises else contextlib.nullcontext()
    with expectation:
        with limits.report_limits(10) as limit:
            assert limit is limits.current()
            assert limit.seconds == 10
            assert limits.progress().enabled == tty
            assert (sys.stdout is not stdout) == tty
            assert (sys.stderr is not stderr) == tty
            sys.stdout.write("out")
            sys.stderr.write("err")
            if raises:
                raise RuntimeError("test")
    assert stdout.writes == ["out"]
    assert stderr.writes == ["err"]
    assert sys.stdout is stdout
    assert sys.stderr is stderr
    assert limits.current().seconds == 0


def test_a_terminal_that_reports_no_width_still_gets_the_text(monkeypatch):
    monkeypatch.setattr(limits.shutil, "get_terminal_size",
                        lambda *args: os.terminal_size((0, 0)))
    stream = FakeStream()
    limits.Progress(stream, clock=lambda: 0.0).update("measuring 2 job(s)")
    assert "measuring 2 job(s)" in stream.writes[0]


def test_mark_resume_keeps_the_first_slice_not_covered():
    limit = limits.TimeLimit()
    limit.current_slice = "A"
    limit.mark_resume()
    limit.current_slice = "B"
    limit.mark_resume()
    assert limit.resume_from == "A"


def test_mark_resume_does_nothing_outside_a_window():
    limit = limits.TimeLimit()
    limit.mark_resume()
    assert limit.resume_from == ""
