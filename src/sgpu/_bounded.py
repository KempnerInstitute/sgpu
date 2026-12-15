import os
import pickle
import selectors
import struct
import subprocess
import sys
import threading
import time
from typing import Any

_HEADER = ">I"
_HEADER_LEN = struct.calcsize(_HEADER)

_PROTOCOL = 4

_HOME = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_BOOTSTRAP = """\
import sys
home, module = sys.argv.pop(1), sys.argv.pop(1)
sys.path[:] = [entry for entry in sys.path if entry != ""]
sys.path.insert(0, home)
import sgpu
del sys.path[0]
import runpy
runpy.run_module(module, run_name="__main__", alter_sys=True)
"""


class Unavailable(Exception):
    pass


def _read_exactly(fd: int, want: int, deadline: float | None) -> bytes | None:
    out = bytearray()
    with selectors.DefaultSelector() as sel:
        sel.register(fd, selectors.EVENT_READ)
        while len(out) < want:
            left = None
            if deadline is not None:
                left = deadline - time.monotonic()
                if left <= 0:
                    return None
            if not sel.select(timeout=left):
                return None
            try:
                chunk = os.read(fd, want - len(out))
            except OSError:
                return None
            if not chunk:
                return None
            out.extend(chunk)
    return bytes(out)


def _write_all(fd: int, data: bytes, deadline: float | None) -> bool:
    view = memoryview(data)
    blocking = os.get_blocking(fd)
    os.set_blocking(fd, False)
    try:
        with selectors.DefaultSelector() as sel:
            sel.register(fd, selectors.EVENT_WRITE)
            while view:
                left = None
                if deadline is not None:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        return False
                if not sel.select(timeout=left):
                    return False
                view = view[os.write(fd, view):]
    finally:
        os.set_blocking(fd, blocking)
    return True


def send(fd: int, payload: Any, deadline: float | None = None) -> None:
    """Writes one frame; raises Unavailable when the reader has not taken it by ``deadline``."""
    body = pickle.dumps(payload, protocol=_PROTOCOL)
    if not _write_all(fd, struct.pack(_HEADER, len(body)) + body, deadline):
        raise Unavailable("request not taken")


def recv(fd: int, deadline: float | None) -> Any:
    header = _read_exactly(fd, _HEADER_LEN, deadline)
    if header is None:
        raise Unavailable("no answer")
    (length,) = struct.unpack(_HEADER, header)
    body = _read_exactly(fd, length, deadline)
    if body is None:
        raise Unavailable("answer truncated")
    return pickle.loads(body)


def _command(module: str) -> list[str]:
    """Runs ``module`` as ``-m`` would, but with this process's sgpu and no working directory.

    ``-m`` puts the working directory first on sys.path, where an ``sgpu`` package or a module
    of the worker's name there would replace this release's code in the worker.
    """
    return [sys.executable, "-c", _BOOTSTRAP, _HOME, module]


class Client:
    def __init__(self, module: str, timeout: float, setup: tuple | None = None) -> None:
        self.module = module
        self.timeout = timeout
        self.setup = setup
        self.dead = False
        self.why = ""
        self._proc: subprocess.Popen | None = None

    def _start(self) -> bool:
        try:
            proc = subprocess.Popen(
                _command(self.module),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=(None if os.environ.get("SGPU_WORKER_DEBUG")
                        else subprocess.DEVNULL),
                bufsize=0, close_fds=True,
                start_new_session=True)
        except (OSError, ValueError) as exc:
            self.abandon("cannot start %s (%s)" % (self.module, exc))
            return False
        self._proc = proc
        if self.setup is not None:
            ok, value = self.ask("setup", *self.setup)
            if not ok:
                if not self.dead:
                    self.abandon("setup refused: %s" % value)
                return False
        return True

    def ask(self, op: str, *args) -> tuple[bool, Any]:
        if self.dead:
            return False, self.why
        if self._proc is None and not self._start():
            return False, self.why
        proc = self._proc
        deadline = time.monotonic() + self.timeout
        try:
            send(proc.stdin.fileno(), (op, args), deadline)
        except Unavailable:
            self.abandon("request not taken within %gs" % self.timeout)
            return False, self.why
        except (OSError, ValueError, AttributeError) as exc:
            self.abandon("could not ask (%s)" % exc)
            return False, self.why
        try:
            status, value = recv(proc.stdout.fileno(), deadline)
        except Unavailable:
            self.abandon("no answer within %gs" % self.timeout)
            return False, self.why
        except (OSError, ValueError, pickle.UnpicklingError, EOFError) as exc:
            self.abandon("unreadable answer (%s)" % exc)
            return False, self.why
        if status != "ok":
            return False, str(value)
        return True, value

    def abandon(self, why: str) -> None:
        """Kills the child without waiting for it; a daemon thread reaps it once it exits."""
        self.dead = True
        self.why = why
        proc, self._proc = self._proc, None
        if proc is None:
            return
        _close_pipes(proc)
        try:
            proc.kill()
        except OSError:
            pass
        threading.Thread(target=proc.wait, name="sgpu-reaper", daemon=True).start()

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        _close_pipes(proc)
        try:
            proc.wait(timeout=self.timeout)
        except Exception:
            self._proc = proc
            self.abandon("did not exit")


def _close_pipes(proc) -> None:
    for stream in (proc.stdin, proc.stdout):
        try:
            stream.close()
        except OSError:
            pass


def serve(handler) -> int:
    out_fd = os.dup(1)
    os.dup2(2, 1)
    in_fd = sys.stdin.fileno()
    while True:
        try:
            op, args = recv(in_fd, None)
        except (Unavailable, OSError, EOFError):
            return 0
        try:
            reply = ("ok", handler(op, args))
        except BaseException as exc:
            reply = ("error", "%s: %s" % (type(exc).__name__, exc))
        try:
            send(out_fd, reply)
        except OSError:
            return 0
