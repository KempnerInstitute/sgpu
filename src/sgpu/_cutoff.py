"""One deadline for a whole network call: the host name lookup, connecting, sending, and the answer."""
import contextlib
import errno
import os
import socket
import threading
import time
from collections.abc import Callable
from typing import Generic, TypeVar

T = TypeVar("T")

_CURRENT = threading.local()


class Expired(Exception):
    """The deadline came while the call was still under way."""


class Cutoff:
    """Shuts down, ``seconds`` from now, every socket it watches, which ends a call blocked on one.

    A socket is held through a descriptor of its own, so the shutdown never reaches a socket
    closed since and its number reused. A socket watched after the deadline is shut down at
    once, so a connection that opens late cannot carry the call on; one that cannot be held is
    refused with OSError instead.
    """

    def __init__(self, seconds: float) -> None:
        self._lock = threading.Lock()
        self._held: list[socket.socket] = []
        self._passed = False
        self._reached = False
        self._done = False
        self._ends = time.monotonic() + max(seconds, 0.0)
        self._timer = threading.Timer(max(seconds, 0.0), self._expire)
        self._timer.daemon = True
        self._timer.start()

    @property
    def passed(self) -> bool:
        """Whether the deadline came before the call was over."""
        with self._lock:
            return self._passed

    @property
    def reached(self) -> bool:
        """Whether a socket was watched before the deadline, so a request may have gone out."""
        with self._lock:
            return self._reached

    def watch(self, sock) -> None:
        held = _hold(sock)
        with self._lock:
            late = self._passed
            if not late:
                self._reached = True
                if held is not None and not self._done:
                    self._held.append(held)
                    return
        if held is not None:
            if late:
                _shut(held)
            held.close()
        elif late:
            raise OSError(errno.ETIMEDOUT, "the call's deadline has passed")

    def call(self, work: Callable[[], T], discard: Callable[[T], object] | None = None) -> T:
        """``work()``, run on a thread of its own under this cutoff and waited for until the deadline.

        What ``work`` returns or raises is the caller's when it ends in time. Otherwise Expired is
        raised at the deadline, even while ``work`` is still looking up a host name or
        connecting, which no shutdown can end. The deadline has passed by then, so a socket the
        thread watches later is shut down at once, and a value it returns later goes to
        ``discard``.
        """
        outcome: _Outcome[T] = _Outcome()
        worker = threading.Thread(target=self._run, args=(work, discard, outcome), daemon=True)
        worker.start()
        try:
            outcome.ready.wait(max(self._ends - time.monotonic(), 0.0))
        finally:
            with self._lock:
                outcome.abandoned = not outcome.ready.is_set()
            if outcome.abandoned:
                self._expire()
        if outcome.abandoned:
            raise Expired("no answer within the deadline")
        if outcome.error is not None:
            raise outcome.error
        return outcome.value

    def _run(self, work: Callable[[], T], discard: Callable[[T], object] | None,
             outcome: "_Outcome[T]") -> None:
        _CURRENT.cutoff = self
        error: BaseException | None = None
        try:
            value = work()
        except BaseException as exc:
            error = exc
        with self._lock:
            late = outcome.abandoned
            if not late:
                outcome.error = error
                if error is None:
                    outcome.value = value
                outcome.ready.set()
        if late and error is None and discard is not None:
            discard(value)

    def _expire(self) -> None:
        with self._lock:
            if self._done:
                return
            self._passed = True
            for held in self._held:
                _shut(held)

    def close(self) -> None:
        """Disarms the deadline and closes the descriptors it held; the sockets stay as they are."""
        self._timer.cancel()
        with self._lock:
            self._done = True
            held, self._held = self._held, []
        for one in held:
            one.close()


class _Outcome(Generic[T]):
    """What a call's thread ended with, and whether its caller stopped waiting first."""

    def __init__(self) -> None:
        self.ready = threading.Event()
        self.abandoned = False
        self.value: T
        self.error: BaseException | None = None


def _hold(sock) -> socket.socket | None:
    """A socket on a descriptor of its own for ``sock``'s, or None when it has none to copy."""
    try:
        copy = os.dup(sock.fileno())
    except (AttributeError, OSError, ValueError):
        return None
    try:
        return socket.socket(fileno=copy)
    except OSError:
        os.close(copy)
        return None


def _shut(held: socket.socket) -> None:
    try:
        held.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


@contextlib.contextmanager
def within(seconds: float):
    """A Cutoff of ``seconds`` for the calls made through its ``call``, closed when the block ends."""
    cutoff = Cutoff(seconds)
    try:
        yield cutoff
    finally:
        cutoff.close()


def watch(sock) -> None:
    """Puts ``sock`` under the cutoff of the call this thread is making, when it is making one."""
    cutoff = getattr(_CURRENT, "cutoff", None)
    if cutoff is not None:
        cutoff.watch(sock)
