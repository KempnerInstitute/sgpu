"""Slurm commands answered by stub scripts, for tests of a command that does not answer."""

import subprocess
import threading
import time

STOP_LIMIT = 30

_CALLS: list[threading.Thread] = []


class Stubs:
    """Stub scripts in place of Slurm commands; every one started is kept, to check or kill."""

    def __init__(self, folder):
        self.folder = folder
        self.scripts = {}
        self.started = []

    def stall(self, name):
        self._write(name, "exec sleep 300\n")

    def answer_nothing(self, name):
        self._write(name, "exit 0\n")

    def refuse(self, name, message):
        self._write(name, "echo '%s' >&2\nexit 1\n" % message)

    def unstartable(self, name):
        """A stub without the execute bit, so starting it fails with PermissionError."""
        self._write(name, "exit 0\n", mode=0o644)

    def _write(self, name, body, mode=0o755):
        script = self.folder / ("stub-" + name)
        script.write_text("#!/bin/sh\n" + body)
        script.chmod(mode)
        self.scripts[name] = str(script)

    def ran(self, name):
        return [proc for proc in self.started if proc.args[0] == self.scripts[name]]

    def stop(self):
        """Kill and reap each stub that still runs, then wait for each call that within() gave
        up on; nothing the test did not start is touched."""
        give_up = time.monotonic() + STOP_LIMIT
        while True:
            for proc in self.started:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
            running = [call for call in _CALLS if call.is_alive()]
            if not running or time.monotonic() > give_up:
                break
            running[0].join(0.05)
        _CALLS.clear()
        assert not running, "a call still ran %ds after its stubs were killed" % STOP_LIMIT


def stubbed(monkeypatch, folder) -> Stubs:
    """Stubs whose scripts run in place of the Slurm commands they name, from subprocess.Popen."""
    found = Stubs(folder)
    guarded = subprocess.Popen

    class Stubbed(guarded):
        def __init__(self, args, *rest, **kwargs):
            stub = found.scripts.get(args[0]) if isinstance(args, list) and args else None
            super().__init__([stub] + args[1:] if stub else args, *rest, **kwargs)
            if stub:
                found.started.append(self)

    monkeypatch.setattr(subprocess, "Popen", Stubbed)
    return found


def within(seconds, call) -> list:
    """What call returned or raised, in a list, once it ends; an empty list if it still runs.

    The thread is kept until Stubs.stop() has waited for it, so no call outlives its test.
    """
    ended = []

    def run():
        try:
            ended.append(call())
        except BaseException as exc:
            ended.append(exc)

    worker = threading.Thread(target=run, daemon=True)
    _CALLS.append(worker)
    worker.start()
    worker.join(seconds)
    return ended
