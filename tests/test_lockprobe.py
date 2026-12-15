import errno
import fcntl
import os
import subprocess
import sys
import time
import types

import pytest

from sgpu import _lockprobe


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(_lockprobe, "_PASSED", set())
    monkeypatch.delenv(_lockprobe.PROBE_ENV, raising=False)


def test_a_good_directory_returns_the_seconds_and_keeps_the_probe_file(tmp_path):
    took = _lockprobe.check(str(tmp_path))
    assert isinstance(took, float) and took >= 0
    assert (tmp_path / ".sgpu-lockprobe").exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses file permissions")
def test_a_read_only_probe_file_returns_the_seconds(tmp_path):
    probe = tmp_path / _lockprobe.PROBE_NAME
    probe.touch()
    probe.chmod(0o444)
    took = _lockprobe.check(str(tmp_path))
    assert isinstance(took, float) and took >= 0


def test_a_directory_that_passed_is_not_probed_again(tmp_path, monkeypatch):
    assert _lockprobe.check(str(tmp_path)) is not None
    monkeypatch.setattr(_lockprobe.subprocess, "Popen",
                        lambda *a, **k: pytest.fail("a second probe started a child"))
    assert _lockprobe.check(str(tmp_path)) is None


def test_zero_turns_the_check_off_and_starts_no_child(tmp_path, monkeypatch):
    monkeypatch.setenv(_lockprobe.PROBE_ENV, "0")
    monkeypatch.setattr(_lockprobe.subprocess, "Popen",
                        lambda *a, **k: pytest.fail("a probe that is off started a child"))
    assert _lockprobe.check(str(tmp_path)) is None
    assert not (tmp_path / ".sgpu-lockprobe").exists()


@pytest.mark.parametrize("value", ["abc", "-1", ".5", "1.", "1e3", " 5", "inf", "nan"])
def test_a_bad_wait_is_refused_and_named(tmp_path, monkeypatch, value):
    monkeypatch.setenv(_lockprobe.PROBE_ENV, value)
    with pytest.raises(ValueError, match=_lockprobe.PROBE_ENV):
        _lockprobe.check(str(tmp_path))


@pytest.mark.parametrize("value", ["15", "12.5"])
def test_a_whole_or_decimal_wait_is_accepted(tmp_path, monkeypatch, value):
    monkeypatch.setenv(_lockprobe.PROBE_ENV, value)
    assert isinstance(_lockprobe.check(str(tmp_path)), float)


def test_a_probe_that_cannot_start_is_refused(tmp_path, monkeypatch):
    def cannot_start(*args, **kwargs):
        raise OSError(errno.EMFILE, "Too many open files")

    monkeypatch.setattr(_lockprobe.subprocess, "Popen", cannot_start)
    with pytest.raises(_lockprobe.Refused, match="could not start"):
        _lockprobe.check(str(tmp_path))


def _run_with_lock_error(tmp_path, monkeypatch, number):
    def lockf(fd, flags):
        if flags & fcntl.LOCK_NB:
            raise OSError(number, "held")

    fake = types.SimpleNamespace(
        LOCK_SH=fcntl.LOCK_SH, LOCK_NB=fcntl.LOCK_NB, LOCK_UN=fcntl.LOCK_UN,
        flock=lambda fd, flags: None, lockf=lockf)
    monkeypatch.setitem(sys.modules, "fcntl", fake)
    monkeypatch.setattr(sys, "argv",
                        ["-c", str(tmp_path / "probe"), str(os.O_RDWR | os.O_CREAT)])
    exec(compile(_lockprobe.CHILD_CODE, "child", "exec"), {})


@pytest.mark.parametrize("number", [errno.EACCES, errno.EAGAIN])
def test_a_held_lock_is_an_answer_for_both_error_numbers(tmp_path, monkeypatch, number):
    _run_with_lock_error(tmp_path, monkeypatch, number)


def test_another_lock_error_ends_the_probe(tmp_path, monkeypatch):
    with pytest.raises(OSError) as raised:
        _run_with_lock_error(tmp_path, monkeypatch, errno.EIO)
    assert raised.value.errno == errno.EIO


def test_an_interrupt_during_the_probe_stops_the_child(tmp_path, monkeypatch):
    monkeypatch.setattr(_lockprobe, "CHILD_CODE", "import time\ntime.sleep(30)\n")
    recorded = []

    class Interrupted(subprocess.Popen):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            recorded.append(self)

        def communicate(self, *args, **kwargs):
            raise KeyboardInterrupt

    monkeypatch.setattr(_lockprobe.subprocess, "Popen", Interrupted)
    try:
        with pytest.raises(KeyboardInterrupt):
            _lockprobe.check(str(tmp_path))
        assert recorded[0].wait(timeout=5) is not None
        assert recorded[0].stderr.closed
    finally:
        if recorded and recorded[0].poll() is None:
            recorded[0].kill()
            recorded[0].wait(timeout=5)
        if recorded:
            recorded[0].stderr.close()


def test_a_probe_that_does_not_answer_is_stalled_at_the_deadline(tmp_path, monkeypatch):
    monkeypatch.setenv(_lockprobe.PROBE_ENV, "0.5")
    monkeypatch.setattr(_lockprobe, "CHILD_CODE", "import time\ntime.sleep(30)\n")
    started = time.monotonic()
    with pytest.raises(_lockprobe.Stalled):
        _lockprobe.check(str(tmp_path))
    assert time.monotonic() - started < 5


def test_a_directory_that_does_not_exist_is_refused(tmp_path):
    missing = os.path.join(str(tmp_path), "missing")
    with pytest.raises(_lockprobe.Refused, match="No such file"):
        _lockprobe.check(missing)


def test_an_existing_file_returns_the_seconds_and_creates_no_probe_file(tmp_path):
    existing = tmp_path / "part.lock"
    existing.write_bytes(b"")
    took = _lockprobe.check(str(tmp_path), existing=str(existing))
    assert isinstance(took, float) and took >= 0
    assert not (tmp_path / ".sgpu-lockprobe").exists()


def test_a_held_existing_file_is_an_answer_from_the_lock_service(tmp_path):
    existing = tmp_path / "part.lock"
    with existing.open("w") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        took = _lockprobe.check(str(tmp_path), existing=str(existing))
    assert isinstance(took, float) and took >= 0
    assert not (tmp_path / ".sgpu-lockprobe").exists()


def test_a_missing_existing_file_is_refused_and_creates_nothing(tmp_path):
    with pytest.raises(_lockprobe.Refused, match="No such file"):
        _lockprobe.check(str(tmp_path), existing=str(tmp_path / "missing.lock"))
    assert list(tmp_path.iterdir()) == []
