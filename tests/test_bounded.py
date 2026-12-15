import errno
import os
import signal
import struct
import subprocess
import sys
import textwrap
import threading
import time

import pytest

from sgpu import _bounded
from tests import child_env

WORKERS = "BOUNDED_PROBE_WORKERS"

RECORD = textwrap.dedent('''
    import os

    with open(os.environ["BOUNDED_PROBE_WORKERS"], "a") as record:
        print(os.getpid(), os.getpgrp(), file=record)
''')

PROBE = RECORD + textwrap.dedent('''
    import time
    from sgpu import _bounded

    LINGER = []


    class Garbled:
        def __reduce__(self):
            return (int, ("not a number",))


    def handler(op, args):
        if op == "setup":
            if args == ("refuse",):
                raise ValueError("no such store")
            return None
        if op == "echo":
            return args
        if op == "big":
            return list(range(args[0]))
        if op == "boom":
            raise ValueError("bad shard")
        if op == "stall":
            time.sleep(3600)
        if op == "garbled":
            return Garbled()
        if op == "linger":
            LINGER.append(True)
            return None
        if op == "where":
            import sgpu
            return __file__, sgpu.__file__
        raise KeyError(op)

    if __name__ == "__main__":
        status = _bounded.serve(handler)
        if LINGER:
            time.sleep(3600)
        raise SystemExit(status)
''')


def _workers(record: str) -> list[tuple[int, int]]:
    """The pid and process group of each worker that wrote itself into ``record`` as it started."""
    try:
        with open(record) as lines:
            return [(int(pid), int(group)) for pid, group in map(str.split, lines)]
    except FileNotFoundError:
        return []


def _group_alive(group: int) -> bool:
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    return True


def _gone(pid: int) -> bool:
    try:
        os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def _end_workers(record: str) -> list[int]:
    """Kills each worker in ``record`` still running, with its process group when it leads one,
    and reaps it, whatever the code under test did; the pids still there 10s later."""
    left = []
    for pid, group in _workers(record):
        try:
            if os.getpgid(pid) != group:
                continue
            if group == pid:
                os.killpg(group, signal.SIGKILL)
            else:
                os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            continue
        left.append(pid)
    give_up = time.monotonic() + 10
    while True:
        left = [pid for pid in left if not _gone(pid)]
        if not left or time.monotonic() > give_up:
            return left
        time.sleep(0.05)


@pytest.fixture
def probe(tmp_path, monkeypatch):
    (tmp_path / "bounded_probe.py").write_text(PROBE)
    old = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path) + (os.pathsep + old if old else ""))
    record = str(tmp_path / "workers")
    monkeypatch.setenv(WORKERS, record)
    yield "bounded_probe"
    assert _end_workers(record) == [], "a worker of this test could not be ended"


DECOY = "raise ImportError('imported from the working directory')\n"


@pytest.fixture
def decoy(tmp_path, monkeypatch):
    """A working directory whose sgpu package, and a probe of the same name, fail on import."""
    here = tmp_path / "work"
    (here / "sgpu").mkdir(parents=True)
    (here / "sgpu" / "__init__.py").write_text(DECOY)
    (here / "bounded_probe.py").write_text(DECOY)
    monkeypatch.chdir(here)
    return here


def test_the_working_directory_supplies_nothing_to_the_worker(probe, decoy, tmp_path):
    import sgpu

    client = _bounded.Client(probe, timeout=30, setup=None)
    try:
        assert client.ask("where") == (True, (str(tmp_path / "bounded_probe.py"),
                                              sgpu.__file__)), client.why
    finally:
        client.close()


@pytest.mark.parametrize("module", ["sgpu.sweep.query_worker", "sgpu.scope.store_worker"])
def test_a_shipped_worker_ignores_an_sgpu_in_the_working_directory(decoy, tmp_path, module):
    setup = (str(tmp_path), True, "") if module == "sgpu.scope.store_worker" else ()
    client = _bounded.Client(module, timeout=30)
    try:
        assert client.ask("setup", *setup) == (True, None), client.why
    finally:
        client.close()
    assert not client.dead


def test_a_question_gets_an_answer(probe):
    client = _bounded.Client(probe, timeout=30, setup=("hello",))
    try:
        assert client.ask("echo", 1, "two") == (True, (1, "two"))
    finally:
        client.close()


def test_a_frame_larger_than_a_pipe_buffer_still_arrives(probe):
    client = _bounded.Client(probe, timeout=60, setup=None)
    try:
        ok, value = client.ask("big", 200000)
        assert ok and len(value) == 200000
    finally:
        client.close()


def test_a_request_larger_than_a_pipe_buffer_still_arrives(probe):
    client = _bounded.Client(probe, timeout=60, setup=None)
    request = b"x" * (8 << 20)
    try:
        assert client.ask("echo", request) == (True, (request,))
    finally:
        client.close()


def test_a_worker_that_never_reads_cannot_hold_a_request_past_the_bound(probe, tmp_path):
    (tmp_path / "deaf_probe.py").write_text(RECORD + "import time\ntime.sleep(3600)\n")
    client = _bounded.Client("deaf_probe", timeout=1.0, setup=None)
    answers = []
    asking = threading.Thread(
        target=lambda: answers.append(client.ask("echo", b"x" * (8 << 20))), daemon=True)
    start = time.monotonic()
    asking.start()
    asking.join(15)
    spent = time.monotonic() - start
    stuck = asking.is_alive()
    if stuck:
        client._proc.kill()
        asking.join(15)
    assert not stuck, "the request write ignored the bound"
    assert spent < 10, "the bound did not hold: %.1fs" % spent
    assert answers == [(False, "request not taken within 1s")]
    assert client.dead and client._proc is None


def test_an_expired_deadline_sends_nothing_and_leaves_the_pipe_blocking():
    read_end, write_end = os.pipe()
    try:
        with pytest.raises(_bounded.Unavailable):
            _bounded.send(write_end, ("ok", "late"), time.monotonic() - 1)
        assert os.get_blocking(write_end)
        _bounded.send(write_end, ("ok", "on time"), time.monotonic() + 5)
        assert _bounded.recv(read_end, time.monotonic() + 5) == ("ok", "on time")
    finally:
        os.close(read_end)
        os.close(write_end)


def test_the_childs_own_failure_does_not_condemn_the_store(probe):
    client = _bounded.Client(probe, timeout=30, setup=None)
    try:
        ok, why = client.ask("boom")
        assert not ok and "bad shard" in why
        assert not client.dead, "one bad answer killed the archive"
        assert client.ask("echo", 5) == (True, (5,))
    finally:
        client.close()


def test_a_child_that_never_answers_is_bounded(probe):
    client = _bounded.Client(probe, timeout=1.0, setup=None)
    start = time.monotonic()
    ok, why = client.ask("stall")
    spent = time.monotonic() - start
    assert not ok and "1s" in why
    assert spent < 10, "the bound did not hold: %.1fs" % spent
    assert client.dead and client.why


def test_giving_up_latches_so_a_report_pays_the_bound_once(probe):
    client = _bounded.Client(probe, timeout=1.0, setup=None)
    client.ask("stall")
    assert client.dead
    start = time.monotonic()
    for _ in range(20):
        ok, _why = client.ask("echo", 1)
        assert not ok
    assert time.monotonic() - start < 1.0, "a dead client was still waiting"
    assert client._proc is None, "a new child was started after giving up"


def _reaped(proc, within=10.0):
    deadline = time.monotonic() + within
    while proc.returncode is None and time.monotonic() < deadline:
        time.sleep(0.05)
    return proc.returncode


def test_abandon_never_waits_for_the_child_and_leaves_the_reaping_to_another_thread():
    called = []
    caller = threading.current_thread()
    release = threading.Event()
    reaped = threading.Event()

    class _Proc:
        returncode = None

        def __init__(self):
            self.stdin = self.stdout = _Stream()

        def kill(self):
            called.append("kill")

        def wait(self, timeout=None):
            called.append(("wait", threading.current_thread() is not caller, timeout))
            release.wait(30)
            reaped.set()

        def poll(self):
            called.append("poll")

        def communicate(self, timeout=None):
            called.append("communicate")

    class _Stream:
        def close(self):
            pass

    client = _bounded.Client("nope", timeout=1.0)
    client._proc = _Proc()
    start = time.monotonic()
    client.abandon("stalled")
    assert time.monotonic() - start < 5, "abandon() waited for the child"
    release.set()
    assert reaped.wait(30), "nothing reaped the killed child"
    assert called == ["kill", ("wait", True, None)]


def test_a_child_given_up_on_is_reaped_with_the_status_it_died_of(probe):
    client = _bounded.Client(probe, timeout=30, setup=None)
    assert client.ask("echo", 1) == (True, (1,)), client.why
    proc = client._proc
    client.timeout = 1.0
    ok, _why = client.ask("stall")
    assert not ok and client.dead
    assert _reaped(proc) == -signal.SIGKILL, "the child was not reaped, or its status was made up"
    with pytest.raises(ChildProcessError):
        os.waitpid(proc.pid, os.WNOHANG)


def test_the_child_leaves_the_terminals_process_group(probe):
    client = _bounded.Client(probe, timeout=30, setup=None)
    try:
        client.ask("echo", 1)
        child = client._proc.pid
        assert os.getsid(child) != os.getsid(os.getpid()), "the child shares our session"
    finally:
        client.close()


def test_the_child_stops_when_its_stdin_closes(probe):
    client = _bounded.Client(probe, timeout=30, setup=None)
    client.ask("echo", 1)
    proc = client._proc
    client.close()
    assert proc.poll() is not None, "the child outlived its parent's request pipe"


def test_a_parent_whose_child_stalls_still_exits_promptly(probe, tmp_path):
    driver = tmp_path / "driver.py"
    driver.write_text(textwrap.dedent('''
        from sgpu import _bounded
        client = _bounded.Client("bounded_probe", timeout=1.0)
        client.ask("stall")
        print("returned")
    '''))
    start = time.monotonic()
    done = subprocess.run([sys.executable, str(driver)], capture_output=True, text=True,
                          timeout=30, env=child_env.environment())
    spent = time.monotonic() - start
    assert "returned" in done.stdout, done.stderr[-2000:]
    assert spent < 15, "the parent took %.1fs to exit with a stalled child" % spent


def test_teardown_ends_the_worker_a_killed_driver_left_behind(probe, tmp_path):
    driver = tmp_path / "driver.py"
    driver.write_text(textwrap.dedent('''
        import sys
        from sgpu import _bounded
        client = _bounded.Client("bounded_probe", timeout=3600)
        if client.ask("linger") == (True, None):
            open(sys.argv[1], "w").close()
        client.ask("stall")
    '''))
    answered = tmp_path / "answered"
    proc = subprocess.Popen([sys.executable, str(driver), str(answered)],
                            env=child_env.environment())
    try:
        give_up = time.monotonic() + 60
        while not answered.exists() and proc.poll() is None and time.monotonic() < give_up:
            time.sleep(0.05)
    finally:
        proc.kill()
        proc.wait()
    assert answered.exists(), "the driver's worker never answered"
    [(pid, group)] = _workers(os.environ[WORKERS])
    assert group == pid and _group_alive(group), "no worker outlived its driver"
    assert _end_workers(os.environ[WORKERS]) == []
    assert not _group_alive(group), "the worker's process group is still there"


class _Unreadable:
    def __getattr__(self, name):
        return getattr(os, name)

    def read(self, fd, size):
        raise OSError(errno.EIO, "input/output error")


def test_an_expired_deadline_gets_no_answer_even_when_one_is_waiting():
    read_end, write_end = os.pipe()
    try:
        _bounded.send(write_end, ("ok", "late"))
        with pytest.raises(_bounded.Unavailable):
            _bounded.recv(read_end, time.monotonic() - 1)
        assert _bounded.recv(read_end, time.monotonic() + 5) == ("ok", "late")
    finally:
        os.close(read_end)
        os.close(write_end)


def test_a_frame_cut_short_by_the_writer_closing_is_reported_as_truncated():
    read_end, write_end = os.pipe()
    os.write(write_end, struct.pack(">I", 100) + b"partial")
    os.close(write_end)
    try:
        with pytest.raises(_bounded.Unavailable) as exc:
            _bounded.recv(read_end, time.monotonic() + 5)
        assert "truncated" in str(exc.value)
    finally:
        os.close(read_end)


def test_a_read_the_os_refuses_is_no_answer_rather_than_an_exception(monkeypatch):
    read_end, write_end = os.pipe()
    try:
        _bounded.send(write_end, ("ok", 1))
        monkeypatch.setattr(_bounded, "os", _Unreadable())
        with pytest.raises(_bounded.Unavailable):
            _bounded.recv(read_end, time.monotonic() + 5)
    finally:
        os.close(read_end)
        os.close(write_end)


def test_a_child_that_cannot_be_started_condemns_the_client_with_the_reason(monkeypatch):
    def cannot_start(*args, **kwargs):
        raise OSError(errno.EMFILE, "Too many open files")

    monkeypatch.setattr(_bounded.subprocess, "Popen", cannot_start)
    client = _bounded.Client("sgpu.scope.store_worker", timeout=5)
    ok, why = client.ask("look", 1, 2)
    assert not ok and client.dead
    assert why == client.why
    assert why.startswith("cannot start sgpu.scope.store_worker")
    assert "Too many open files" in why
    assert client.ask("look", 1, 2) == (False, why)


def test_a_setup_the_child_refuses_fails_the_question_and_every_later_one(probe):
    client = _bounded.Client(probe, timeout=30, setup=("refuse",))
    try:
        ok, why = client.ask("echo", 1)
        assert not ok and "setup refused" in why and "no such store" in why
        assert client.dead, "a child without its setup must never answer a later question"
        assert client.ask("echo", 2) == (False, why)
    finally:
        client.close()


def test_a_child_that_died_between_questions_is_given_up_on_at_once(probe):
    client = _bounded.Client(probe, timeout=30, setup=None)
    assert client.ask("echo", 1) == (True, (1,))
    client._proc.kill()
    client._proc.wait(timeout=10)
    start = time.monotonic()
    ok, why = client.ask("echo", 2)
    assert not ok and client.dead
    assert why.startswith("could not ask")
    assert time.monotonic() - start < 5, "a dead child was waited on"


def test_an_answer_that_cannot_be_decoded_condemns_the_child(probe):
    client = _bounded.Client(probe, timeout=30, setup=None)
    ok, why = client.ask("garbled")
    assert not ok and client.dead
    assert why.startswith("unreadable answer") and "not a number" in why
    assert client._proc is None


def test_abandon_tolerates_a_child_and_pipes_that_are_already_gone():
    class _Closed:
        def close(self):
            raise OSError(errno.EBADF, "bad file descriptor")

    class _Proc:
        returncode = None
        stdin = stdout = _Closed()

        def kill(self):
            raise ProcessLookupError(errno.ESRCH, "no such process")

        def wait(self, timeout=None):
            return 0

    client = _bounded.Client("nope", timeout=1.0)
    client._proc = _Proc()
    client.abandon("stalled")
    assert client.dead and client.why == "stalled"
    assert client._proc is None


def test_closing_a_client_that_never_started_a_child_is_harmless():
    client = _bounded.Client("nope", timeout=1.0)
    client.close()
    client.close()
    assert not client.dead and client.why == ""


def test_close_waits_only_the_bound_and_then_kills_the_child():
    calls = []

    class _Closed:
        def close(self):
            raise OSError(errno.EPIPE, "broken pipe")

    class _Proc:
        returncode = None
        stdin = stdout = _Closed()

        def wait(self, timeout=None):
            calls.append(("wait", timeout))
            if timeout is not None:
                raise subprocess.TimeoutExpired("worker", timeout)

        def kill(self):
            calls.append(("kill",))

    client = _bounded.Client("nope", timeout=2.5)
    client._proc = _Proc()
    client.close()
    assert client.dead and client.why == "did not exit"
    assert calls[:2] == [("wait", 2.5), ("kill",)]


def test_a_child_that_lingers_after_its_pipe_closes_is_killed(probe):
    client = _bounded.Client(probe, timeout=30, setup=None)
    assert client.ask("linger") == (True, None)
    proc = client._proc
    client.timeout = 0.5
    client.close()
    assert client.dead and client.why == "did not exit"
    assert _reaped(proc) == -signal.SIGKILL


@pytest.mark.parametrize("op, bound", [("echo", 30), ("linger", 0.5)],
                         ids=["exits", "lingers"])
def test_close_leaves_neither_pipe_open_whether_or_not_the_child_exits(probe, op, bound):
    client = _bounded.Client(probe, timeout=30, setup=None)
    assert client.ask(op)[0]
    proc = client._proc
    client.timeout = bound
    client.close()
    assert proc.stdin.closed and proc.stdout.closed


def test_a_child_whose_parent_stopped_listening_exits_cleanly(probe):
    proc = subprocess.Popen([sys.executable, "-m", probe], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            env=child_env.environment())
    proc.stdout.close()
    _bounded.send(proc.stdin.fileno(), ("echo", (1,)))
    proc.stdin.close()
    assert proc.wait(timeout=30) == 0
