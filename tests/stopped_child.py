"""Stop a copying child process with SIGTERM while its source is held under an exclusive lock."""

import os
import pathlib
import signal
import sqlite3
import subprocess
import sys
import time

import sgpu
from tests import child_env

SOURCE_ROOT = str(pathlib.Path(sgpu.__file__).resolve().parents[1])


def staged(folder, suffix: str) -> list:
    return sorted(name for name in os.listdir(str(folder)) if name.endswith(suffix))


def stopped_while_locked(tmp_path, locked, code: str, folder, suffix: str):
    """Run code in a child while locked is held, and SIGTERM the child once it stages a file.

    The child gets an empty scope.toml and runs in tmp_path, so no site configuration reaches
    it. It is signalled once a file ending in suffix appears in folder, or after a minute, a
    deadline of the test's own. Returns whether that file appeared, the child's exit status
    and its stderr.
    """
    empty = tmp_path / "scope-empty.toml"
    empty.write_text("")
    env = child_env.environment(PYTHONPATH=SOURCE_ROOT, SGPU_SCOPE_CONFIG=str(empty))
    holder = sqlite3.connect(str(locked), isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    child = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, env=env, cwd=str(tmp_path))
    try:
        give_up = time.monotonic() + 60
        while (not staged(folder, suffix) and child.poll() is None
               and time.monotonic() < give_up):
            time.sleep(0.05)
        appeared = bool(staged(folder, suffix))
        child.send_signal(signal.SIGTERM)
        _out, err = child.communicate(timeout=60)
    finally:
        if child.poll() is None:
            child.kill()
            child.communicate()
        holder.execute("ROLLBACK")
        holder.close()
    return appeared, child.returncode, err
