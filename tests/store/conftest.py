import pytest

from sgpu.store import collect
from tests.patching import patched_everywhere


@pytest.fixture(autouse=True)
def site_partitions(tmp_path_factory, monkeypatch):
    path = tmp_path_factory.mktemp("store-config") / "store.toml"
    path.write_text('[store]\npartitions = ["kempner*"]\n')
    monkeypatch.setenv("SGPU_STORE_CONFIG", str(path))
    return path


@pytest.fixture(autouse=True)
def site_partition_names(monkeypatch):
    """The partitions sinfo would list, so collecting never asks the real scheduler."""
    with patched_everywhere(monkeypatch, (collect, "known_partitions",
                                          lambda timeout: ["kempner", "kempner_h100",
                                                           "kempner_h200"])):
        yield
