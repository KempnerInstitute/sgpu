import os
import pathlib
import time

import pytest

from sgpu.view import collect, tree

FIXTURES = pathlib.Path(__file__).parent / "fixtures"

NONFINITE = ("NaN", "inf", "-inf")


@pytest.fixture(autouse=True)
def _eastern_timezone():
    saved = os.environ.get("TZ")
    os.environ["TZ"] = "EST5EDT,M3.2.0,M11.1.0"
    time.tzset()
    yield
    if saved is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = saved
    time.tzset()


@pytest.fixture(autouse=True)
def _no_site_config(tmp_path, monkeypatch):
    empty = tmp_path / "empty-config.toml"
    empty.write_text("")
    monkeypatch.setenv("SGPU_VIEW_CONFIG", str(empty))
    return empty


def parse_fixture(name="ts_sample.csv"):
    return collect.parse((FIXTURES / name).read_text())


def gpu_percent_sample(cells_by_job):
    """One card per job, one sample a minute, whose GPU% cells are the given strings."""
    columns = ["JOBID", "USER", "EPOCH", "TIME", "NODE", "GPU", "MODEL", "GPU%"]
    rows = [dict(zip(columns, [jobid, "u", str(1700000000 + 60 * index), "", "n1", "0",
                               "A100", cell]))
            for jobid, cells in cells_by_job.items() for index, cell in enumerate(cells)]
    return columns, rows


def gpu_percent_tree(cells_by_job):
    return tree.build(*gpu_percent_sample(cells_by_job))


@pytest.fixture
def sample():
    return parse_fixture()


@pytest.fixture
def live_sample():
    return parse_fixture("live_onejob.csv")
