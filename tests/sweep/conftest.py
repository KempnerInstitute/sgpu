
import errno
import os
import stat
import time

import pytest

from sgpu.scope import config as scope_config
from sgpu.scope import slurm as scope_slurm
from sgpu.scope.models import TS_ID_COLUMNS, TS_UUID
from sgpu.scope.select import Measurement
from sgpu.sweep import kill_jobs, load_store, operator_gate, records, settings
from tests.patching import patched_everywhere


def measurement(rows, runtimes=None):
    """Typed rows as the sweep's measurement returns them, or None when there are none."""
    if not rows:
        return None
    columns = list(rows[0])
    return Measurement(columns, [c for c in columns if c not in TS_ID_COLUMNS + [TS_UUID]],
                       list(rows), dict(runtimes or {}))


def judged_health(**kw):
    """A health snapshot of run R1 in partition gpu that the gate judged healthy, with every
    field the gate's checks read."""
    base = dict(partition="gpu", run_id="R1", swept_at=records.utcnow(), window="180m",
                slurm_jobs=10, classified_jobs=10, measured_jobs=10, no_data_jobs=0,
                power_units=10, zero_power_units=0, power_gpus=10, zero_power_gpus=0,
                wasteful_jobs=1, gpu_wasteful_jobs=0, qualified_jobs=1, gpu_qualified_jobs=0,
                either_qualified_jobs=1, identity_ok=True, coverage=0.99,
                window_end=int(time.time()), maint_reservations=[], reservation_ok=True,
                partition_nodes=50, disrupted_nodes=0, disruption_ok=True, nodes_now_ok=True,
                nodes_now_total=50, unhealthy_nodes_now=0, problem_nodes={}, slurm_ok=True,
                slurm_latency_s=0.2, sched_ok=True, sched_agent_queue=0,
                sched_last_cycle_us=200000, silent_nodes=[], silent_node_count=0,
                nodes_with_jobs=40, unexpanded_jobs=0, healthy=True, reasons=[], notes=[],
                judged_labels=["wasteful"], history_median=None, history_runs=0)
    base.update(kw)
    return base


def round_record(run_id="R1", healthy=True, reasons=(), **kw):
    """A round record of ``run_id`` that the loader and the kill stage accept."""
    base = dict(schema=1, run_id=run_id, decided_at=records.utcnow(), healthy=healthy,
                reasons=list(reasons), unchecked=[], partitions={"gpu": "healthy"},
                partitions_judged=1, partitions_refused=0, classified_jobs=10,
                confirmed_jobs=1, history_median=None, history_runs=0,
                judged_labels=["wasteful"], checks=[])
    base.update(kw)
    return base


@pytest.fixture(scope="session")
def _empty_config(tmp_path_factory):
    path = tmp_path_factory.mktemp("sgpu sweep") / "empty-config.toml"
    path.write_text("")
    return str(path)


@pytest.fixture(autouse=True)
def _no_site_config(monkeypatch, _empty_config):
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", _empty_config)
    settings._CONFIG_CACHE.clear()


@pytest.fixture(autouse=True)
def _output_elsewhere(monkeypatch, tmp_path_factory):
    """Points the output directory at a new temporary one, and fails a test that still
    writes the default one, out/, into the working directory."""
    stray = os.path.abspath("out")
    there = os.path.exists(stray)
    monkeypatch.setenv("SGPU_SWEEP_BASE", str(tmp_path_factory.mktemp("sweep-base")))
    yield
    assert there or not os.path.exists(stray), "the test wrote %s" % stray


@pytest.fixture(autouse=True)
def _no_site_jobstats(monkeypatch):
    """A jobstats install on the test host must not supply an endpoint or scrape interval."""
    with patched_everywhere(monkeypatch, (scope_config, "_discover_site_jobstats_dir",
                                          lambda: None)):
        yield


@pytest.fixture(autouse=True)
def _operator(monkeypatch):
    def no_real_sacctmgr(user, timeout=5.0):
        raise AssertionError(
            "a test reached the real sacctmgr (user=%r). Stub "
            "sgpu.sweep.operator_gate._sacctmgr, or admin_level above it." % user)

    with patched_everywhere(monkeypatch, (operator_gate, "_sacctmgr", no_real_sacctmgr),
                            (operator_gate, "admin_level",
                             lambda user, timeout=5.0: ("Administrator", ""))):
        yield


@pytest.fixture
def cancels_jobs(monkeypatch):
    """Turns on the switch this release ships off, for tests that cancel against faked Slurm."""
    monkeypatch.setattr(kill_jobs, "CANCELS_JOBS", True)


@pytest.fixture
def empty_store(tmp_path):
    handle = load_store.connect(str(tmp_path / "idle.sqlite3"))
    yield handle
    handle.close()


class _Fsyncs(list):
    """Each fsync as (whether it was of a directory, (st_dev, st_ino)), in order."""

    fail_directories = False

    @staticmethod
    def of(path, directory=True):
        info = os.stat(path)
        return directory, (info.st_dev, info.st_ino)


@pytest.fixture
def fsyncs(monkeypatch):
    """Every fsync, recorded; set ``fail_directories`` to make each one of a directory fail."""
    calls = _Fsyncs()
    real = os.fsync

    def spy(fd):
        directory = stat.S_ISDIR(os.fstat(fd).st_mode)
        if directory and calls.fail_directories:
            raise OSError(errno.EIO, "Input/output error")
        calls.append((directory, calls.of(fd, directory)[1]))
        real(fd)

    with patched_everywhere(monkeypatch, (os, "fsync", spy)):
        yield calls


@pytest.fixture
def replace_fails(monkeypatch):
    """Call it with a path, and every os.replace of that file fails with EIO, as on a bad disk."""
    real = os.replace
    failing: set = set()

    def replace(src, dst, *args, **kwargs):
        if os.fspath(src) in failing:
            raise OSError(errno.EIO, "Input/output error")
        return real(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", replace)
    return lambda path: failing.add(os.fspath(path))


def _fails(monkeypatch, name: str, error: int):
    real = getattr(os, name)
    failing: set = set()

    def call(path=".", *args, **kwargs):
        if isinstance(path, (str, os.PathLike)) and os.fspath(path) in failing:
            raise OSError(error, os.strerror(error), os.fspath(path))
        return real(path, *args, **kwargs)

    def fail(path):
        failing.add(os.fspath(path))

    fail.clear = failing.clear
    monkeypatch.setattr(os, name, call)
    return fail


@pytest.fixture
def stat_fails(monkeypatch):
    """Call it with a path, and every os.stat of that path fails with EIO, as on a lost mount;
    ``clear()`` ends every failure it started."""
    return _fails(monkeypatch, "stat", errno.EIO)


@pytest.fixture
def scandir_fails(monkeypatch):
    """Call it with a directory, and every os.scandir of it fails with EACCES, as for a
    directory that cannot be read."""
    return _fails(monkeypatch, "scandir", errno.EACCES)


@pytest.fixture
def unsearchable():
    """Call it with a directory, and it loses search permission until the test ends; skips the
    test as root, which searches a directory whatever its mode."""
    if os.geteuid() == 0:
        pytest.skip("root searches a directory whatever its mode")
    locked: list = []

    def lock(path):
        os.chmod(path, 0o600)
        locked.append(path)

    yield lock
    for path in locked:
        os.chmod(path, 0o700)


@pytest.fixture
def accounting(monkeypatch):
    """A faked ``sacct -D``: fill ``runs`` with job id -> [(start_s, restarts)], or None to fail.

    ``asked`` lists the job ids it was asked about, in order.
    """
    runs: dict = {}
    asked: list = []

    def sacct(cmd, timeout, what, soft=False):
        jobid = cmd[cmd.index("-j") + 1]
        asked.append(jobid)
        listed = runs.get(jobid, [])
        if listed is None:
            return None
        return "".join("%s|%d\n" % (time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(start)),
                                    restarts) for start, restarts in listed)

    with patched_everywhere(monkeypatch, (scope_slurm, "run_capture", sacct)):
        yield runs, asked
