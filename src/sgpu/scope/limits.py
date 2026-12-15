"""The --max-time limit on one sgpu scope report, and its progress line on a terminal."""

import contextlib
import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterator
from typing import TextIO


class TimeLimit:
    """The time left of one report's --max-time; seconds <= 0 sets none."""

    def __init__(self, seconds: float = 0, clock: Callable[[], float] = time.monotonic) -> None:
        self.seconds = seconds
        self.cut: set[str] = set()
        self.not_measured = 0
        self.unread_slices = 0
        self.current_slice = ""
        self.resume_from = ""
        self.window_end = ""
        self._lock = threading.Lock()
        self._clock = clock
        self._end = clock() + seconds if seconds > 0 else None

    def left(self) -> float | None:
        if self._end is None:
            return None
        return max(0.0, self._end - self._clock())

    def expired(self) -> bool:
        left = self.left()
        return left is not None and left <= 0

    def cap(self, timeout: float) -> float:
        left = self.left()
        if left is None:
            return timeout
        return max(0.001, min(timeout, left))

    def cut_job(self, jobid: str) -> None:
        with self._lock:
            self.cut.add(jobid)

    def leave_out(self, count: int) -> None:
        with self._lock:
            self.not_measured += count

    def mark_resume(self) -> None:
        with self._lock:
            if not self.resume_from and self.current_slice:
                self.resume_from = self.current_slice

    @property
    def stopped(self) -> bool:
        return self.expired() and bool(self.not_measured or self.unread_slices)


def format_span(seconds: float) -> str:
    whole = max(0, int(seconds))
    if whole >= 3600:
        hours, rest = divmod(whole, 3600)
        return "%dh%02dm" % (hours, rest // 60) if rest // 60 else "%dh" % hours
    if whole >= 60:
        minutes, rest = divmod(whole, 60)
        return "%dm%02ds" % (minutes, rest) if rest else "%dm" % minutes
    return "%ds" % whole


class Progress:
    """One status line on a terminal, rewritten in place; silent unless the stream is a TTY."""

    INTERVAL = 0.25

    def __init__(self, stream: TextIO | None = None, limit_seconds: float = 0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.stream = stream
        self.enabled = stream is not None and bool(getattr(stream, "isatty", lambda: False)())
        self.limit_seconds = limit_seconds
        self.phase = ""
        self.measured = 0
        self.total: int | None = None
        self.started = clock()
        self.visible = False
        self.last_draw: float | None = None
        self.lock = threading.RLock()
        self._clock = clock

    def update(self, phase: str | None = None, measured: int = 0,
               total: int | None = None) -> None:
        with self.lock:
            if phase is not None:
                self.phase = phase
            if total is not None:
                self.total = total
            self.measured += measured
            now = self._clock()
            if not self.enabled or (self.last_draw is not None
                                    and now - self.last_draw < self.INTERVAL):
                return
            self._draw(now)

    def _draw(self, now: float) -> None:
        text = "sgpu scope: " + ("%s; " % self.phase if self.phase else "")
        text += "%d job(s) measured" % self.measured
        if self.total is not None:
            text += " of %d" % self.total
        text += "; %s" % format_span(now - self.started)
        if self.limit_seconds > 0:
            text += " of %s" % format_span(self.limit_seconds)
        width = (shutil.get_terminal_size((80, 24)).columns or 80) - 1
        assert self.stream is not None
        self.stream.write("\r" + text[:width] + "\x1b[K")
        self.stream.flush()
        self.visible = True
        self.last_draw = now

    def clear(self) -> None:
        with self.lock:
            if self.visible and self.stream is not None:
                self.stream.write("\r\x1b[K")
                self.stream.flush()
            self.visible = False


class _ClearingStream:
    """``stream`` that clears a visible progress line before each write, from any thread."""

    def __init__(self, stream: TextIO, progress: Progress) -> None:
        self._stream = stream
        self._progress = progress

    def write(self, text: str) -> int:
        with self._progress.lock:
            self._progress.clear()
            return self._stream.write(text)

    def flush(self) -> None:
        self._stream.flush()

    def __getattr__(self, name: str):
        return getattr(self._stream, name)


_LIMIT = TimeLimit()
_PROGRESS = Progress()


def current() -> TimeLimit:
    return _LIMIT


def progress() -> Progress:
    return _PROGRESS


@contextlib.contextmanager
def report_limits(seconds: float) -> Iterator[TimeLimit]:
    """Set the report's limit and progress line; stdout and stderr clear the line as they write."""
    global _LIMIT, _PROGRESS
    saved_out, saved_err = sys.stdout, sys.stderr
    _LIMIT, _PROGRESS = TimeLimit(seconds), Progress(saved_err, seconds)
    if _PROGRESS.enabled:
        sys.stdout = _ClearingStream(saved_out, _PROGRESS)
        sys.stderr = _ClearingStream(saved_err, _PROGRESS)
    try:
        yield _LIMIT
    finally:
        _PROGRESS.clear()
        sys.stdout, sys.stderr = saved_out, saved_err
        _LIMIT, _PROGRESS = TimeLimit(), Progress()
