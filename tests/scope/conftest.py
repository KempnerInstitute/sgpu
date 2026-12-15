import base64
import gzip
import io
import json

import pytest

from sgpu.scope import config as config_module
from sgpu.scope import extra_metric, report, running, slurm, source
from sgpu.scope.jobstats import GIB
from sgpu.scope.slurm import JobRecord
from tests.patching import patched_everywhere


class FakeTty(io.StringIO):
    def isatty(self) -> bool:
        return True


def make_jobstats(stats: dict) -> str:
    return "JS1:" + base64.b64encode(gzip.compress(json.dumps(stats).encode())).decode()


@pytest.fixture
def stream_window(monkeypatch):
    from sgpu.scope import select as select_mod

    def install(slices):
        monkeypatch.setattr(select_mod, "fetch_window",
                            lambda selection, timeout: iter(list(slices)))
    return install


GPU_STATS = {
    "total_time": 100,
    "nodes": {
        "node01": {
            "total_time": 150,
            "cpus": 2,
            "used_memory": 8 * GIB,
            "total_memory": 16 * GIB,
            "gpu_utilization": {"0": 90, "1": 50},
            "gpu_used_memory": {"0": 48 * GIB, "1": 32 * GIB},
            "gpu_total_memory": {"0": 80 * GIB, "1": 80 * GIB},
        }
    },
}

CPU_STATS = {
    "total_time": 100,
    "nodes": {
        "node02": {
            "total_time": 50,
            "cpus": 1,
            "used_memory": 4 * GIB,
            "total_memory": 8 * GIB,
        }
    },
}

DEFAULT_CONFIG = config_module.Config(
    prometheus_url=None,
    sampling_period=60,
    sampling_period_explicit=False,
    site_prom_config_path=None,
    thresholds=config_module.Thresholds(),
    defaults=config_module.Defaults(workers=8, timeout=60.0),
)


def _reset_catalogs() -> None:
    config_module.build_catalogs({}, source.DEFAULT_PREFERENCE,
                                 source.DEFAULT_HOST_PREFERENCE)


def _clear_hostlist_caches() -> None:
    slurm._HOSTLIST.clear()
    running._JOB_NODES.clear()


@pytest.fixture(autouse=True)
def no_real_scheduler(monkeypatch):
    def no_scheduler(cmd, timeout, what, soft=False):
        raise AssertionError(
            "a test reached the real scheduler: %s. Stub sgpu.scope.slurm.run_capture "
            "(or the seam above it) in the test." % " ".join(map(str, cmd[:3])))

    with patched_everywhere(monkeypatch, (slurm, "run_capture", no_scheduler)):
        yield


@pytest.fixture(autouse=True)
def no_slurm_host_figures(monkeypatch):
    """sacct host figures are absent unless a test supplies them."""
    with patched_everywhere(monkeypatch, (extra_metric, "collect", lambda jobids, timeout, **_kw: {})):
        yield


@pytest.fixture(autouse=True)
def hermetic_config():
    _reset_catalogs()
    config_module.set_config(DEFAULT_CONFIG)
    report.set_palette(DEFAULT_CONFIG.palette)
    _clear_hostlist_caches()
    yield
    config_module.reset_config()
    report.set_palette(config_module.Palette())
    _reset_catalogs()
    _clear_hostlist_caches()


@pytest.fixture
def gpu_record():
    return JobRecord(jobid="100", state="COMPLETED", name="train", runtime="01:00:00",
                     nodes="1", gpus=2, stats=GPU_STATS, start=1000, end=1100, duration=100,
                     jobid_raw="100", cluster="odyssey", user="alice")


@pytest.fixture
def cpu_record():
    return JobRecord(jobid="200", state="COMPLETED", name="prep", runtime="00:30:00",
                     nodes="1", gpus=0, stats=CPU_STATS, start=2000, end=2100, duration=100,
                     jobid_raw="200", cluster="odyssey", user="bob")
