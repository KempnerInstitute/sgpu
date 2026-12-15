import io
import os
import signal
import stat
import subprocess
import sys
import threading
import time
import types

import pytest

from sgpu.sweep import settings, storage_health, sweep

FINDINGS = (
    "Filesystem health  -  x\n"
    "\x1b[33m  WARN    \x1b[0m /n/a 88% full\n"
    "  CRIT     /n/a unresponsive - stat -f did not return\n"
    "  OK       fine\n"
    "  -        info line\n")


def _script(tmp_path, body):
    path = tmp_path / "fs_health.sh"
    path.write_text("#!/bin/bash\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def test_findings_strips_color_and_keeps_only_warn_and_crit():
    got = storage_health.findings(FINDINGS)
    assert got == {"crit": ["/n/a unresponsive - stat -f did not return"],
                   "warn": ["/n/a 88% full"]}


def test_exit_code_and_findings_come_back_per_path(tmp_path):
    script = _script(tmp_path, 'echo "  CRIT     $2 is down"; exit 2\n')
    got = storage_health.snapshot(["/n/a"], 30, script=script)
    assert got == {"storage_status": {"/n/a": {"exit": 2, "crit": ["/n/a is down"],
                                              "warn": []}}}


def test_healthy_script_is_exit_zero(tmp_path):
    script = _script(tmp_path, 'echo "  OK       fine"; exit 0\n')
    one = storage_health.snapshot(["/n/a"], 30, script=script)["storage_status"]["/n/a"]
    assert one == {"exit": 0, "crit": [], "warn": []}


def test_the_stuck_process_scan_is_off_unless_asked(tmp_path):
    script = _script(tmp_path, 'echo "$@" > "$(dirname "$0")/args"; exit 0\n')
    storage_health.snapshot(["/n/a"], 30, script=script)
    assert "--no-procs" in (tmp_path / "args").read_text()
    storage_health.snapshot(["/n/a"], 30, scan_procs=True, script=script)
    assert "--no-procs" not in (tmp_path / "args").read_text()


PYTHON_CHECK = """#!{python}
from sys import argv, exit
print("  WARN     %s answered %s" % (argv[2], " ".join(argv[1:])))
exit(1)
"""


def test_a_configured_program_runs_under_the_interpreter_its_first_line_names(tmp_path):
    program = tmp_path / "check.py"
    program.write_text(PYTHON_CHECK.format(python=sys.executable))
    program.chmod(0o755)
    one = storage_health.snapshot(["/n/a"], 30, script=str(program))["storage_status"]["/n/a"]
    assert one == {"exit": 1, "crit": [], "warn": ["/n/a answered -f /n/a -t 7 --no-procs"]}


def test_a_program_that_is_not_executable_is_reported_and_not_run(tmp_path):
    program = tmp_path / "check.sh"
    program.write_text('#!/bin/bash\ntouch "$0.ran"\nexit 0\n')
    program.chmod(0o644)
    one = storage_health.snapshot(["/n/a"], 30, script=str(program))["storage_status"]["/n/a"]
    assert one["exit"] is None
    assert "%s is not an executable file" % program in one["crit"][0]
    assert "storage_script" in one["crit"][0]
    assert not (tmp_path / "check.sh.ran").exists()


def test_a_message_names_the_configured_program(tmp_path):
    program = tmp_path / "site-check"
    program.write_text("#!/bin/bash\nsleep 60\n")
    program.chmod(0o755)
    one = storage_health.check_path(str(program), "/n/a", 1)
    assert one["crit"][0].startswith("site-check did not finish in 1s")


def test_a_hung_script_is_killed_and_reported(tmp_path):
    script = _script(tmp_path, "sleep 60\n")
    one = storage_health.check_path(script, "/n/a", 1)
    assert one["exit"] is None and "did not finish" in one["crit"][0]


class _Unkillable:
    """A check stuck in uninterruptible I/O: SIGKILL does not end it and its output stays open."""

    pid = 4242

    def __init__(self, ends_after=None):
        self.stdout = io.StringIO()
        self.reaped = threading.Event()
        self.ends_after = ends_after
        self.calls = 0

    def communicate(self, timeout=None):
        self.calls += 1
        if self.ends_after is not None and self.calls > self.ends_after:
            return "", None
        raise subprocess.TimeoutExpired("fs_health.sh", timeout)

    def wait(self):
        self.reaped.set()
        return -9


def _spawning(monkeypatch, child, kill=None):
    killed = []

    def killpg(pid, sig):
        killed.append((pid, sig))
        if kill is not None:
            raise kill

    monkeypatch.setattr(storage_health.subprocess, "Popen", lambda *a, **k: child)
    monkeypatch.setattr(storage_health.os, "killpg", killpg)
    monkeypatch.setattr(storage_health, "REAP_SECONDS", 0.05)
    return killed


def test_a_check_that_outlives_sigkill_is_given_up_on_and_reaped_in_the_background(monkeypatch):
    child = _Unkillable()
    killed = _spawning(monkeypatch, child)
    started = time.monotonic()
    one = storage_health.check_path("/site/fs_health.sh", "/n/a", 0.05)
    assert time.monotonic() - started < 5
    assert one["exit"] is None
    assert one["crit"] == ["fs_health.sh did not finish in 0.05s and was still running 0.05s "
                           "after it was killed"]
    assert killed == [(4242, signal.SIGKILL)] and child.stdout.closed
    assert child.reaped.wait(5), "nothing was left to reap the child"


def test_a_check_whose_group_ended_as_it_was_killed_is_reported_unfinished(monkeypatch):
    child = _Unkillable(ends_after=1)
    _spawning(monkeypatch, child, kill=ProcessLookupError())
    one = storage_health.check_path("/site/fs_health.sh", "/n/a", 0.05)
    assert one == {"exit": None, "crit": ["fs_health.sh did not finish in 0.05s"], "warn": []}
    assert not child.reaped.is_set()


def test_a_missing_script_is_reported_not_raised(tmp_path):
    got = storage_health.snapshot(["/n/a"], 30, script=str(tmp_path / "gone.sh"))
    assert got["storage_status"]["/n/a"]["exit"] is None


def test_no_paths_means_no_snapshot_keys():
    assert storage_health.snapshot([], 30) == {}


def test_the_shipped_script_exists_and_is_executable():
    path = storage_health.script_path()
    if path is None:
        pytest.skip("sgpu is imported from an installed copy, not from a checkout")
    assert os.access(path, os.X_OK)


def test_a_configured_absolute_script_is_used_as_written():
    assert storage_health.configured_script("/opt/site/check.sh") == "/opt/site/check.sh"


def test_a_relative_script_resolves_beside_the_health_config(tmp_path, monkeypatch):
    config = tmp_path / "sweep-health-gate.toml"
    config.write_text("[health]\n")
    monkeypatch.setenv("SGPU_SWEEP_HEALTH_CONFIG", str(config))
    assert storage_health.configured_script("check.sh") == str(tmp_path / "check.sh")


def test_an_unset_script_falls_back_to_the_checkout_copy(monkeypatch):
    monkeypatch.setattr(storage_health, "script_path", lambda: "/checkout/bin/health/fs_health.sh")
    assert storage_health.configured_script("") == "/checkout/bin/health/fs_health.sh"


def test_a_missing_script_names_the_setting_that_fixes_it():
    storage_health._CACHE.clear()
    found = storage_health.snapshot(["/data"], 5.0, script="/nowhere/check.sh")
    crit = found["storage_status"]["/data"]["crit"][0]
    assert "/nowhere/check.sh" in crit and "storage_script" in crit


@pytest.mark.parametrize("where,text", [
    ("[health]", '[health]\nstorage_paths = ["/scratch"]\nstorage_script = false\n'),
    ("[health.gpu]", '[health]\nstorage_paths = ["/scratch"]\n[health.gpu]\nstorage_script = false\n'),
], ids=["global", "per-partition"])
def test_a_storage_script_that_is_not_a_string_stops_the_sweep_before_any_storage_check(
        tmp_path, monkeypatch, where, text):
    config = tmp_path / "sweep.toml"
    config.write_text(text)
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(config))
    settings._CONFIG_CACHE.clear()
    storage_health._CACHE.clear()
    probed = []
    monkeypatch.setattr(storage_health, "check_path",
                        lambda *a, **k: probed.append(a) or {"exit": 0, "crit": [], "warn": []})
    monkeypatch.setattr(sweep, "identities_for", lambda partition, plan: ({}, True))
    monkeypatch.setattr(sweep, "sweep_partition", lambda *a, **k: [])
    monkeypatch.setattr(sweep.disruption, "snapshot", lambda *a, **k: {})
    plan = types.SimpleNamespace(cfg=None, specs=[], sweep_options=None, workers=1, timeout=5.0,
                                 min_elapsed=0, run_id="R1", window_label="180m",
                                 min_idle="180m", dry_run=False, idle_gpus="all",
                                 cpu_jobs=False, cpu_idle_count=1)
    with pytest.raises(settings.ConfigError) as raised:
        sweep.measure_partition("gpu", plan)
    assert str(raised.value) == "%s storage_script must be a string, not False" % where
    assert probed == []
