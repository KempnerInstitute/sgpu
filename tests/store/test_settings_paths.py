import os

import pytest

from sgpu.scope.errors import ScopeError
from sgpu.store import settings


def test_the_store_config_is_also_looked_for_in_the_checkout(tmp_path, monkeypatch):
    checkout = str(tmp_path / "checkout")
    monkeypatch.setattr(settings, "repo_root", lambda: checkout)
    assert settings.config_search_paths() == (
        os.path.join(os.getcwd(), "store.toml"),
        os.path.join(checkout, "configfiles", "store.toml"),
        os.path.join(checkout, "store.toml"),
        os.path.join(os.environ["XDG_CONFIG_HOME"], "sgpu", "store.toml"))


def test_a_shard_granularity_other_than_month_or_year_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "store.toml"
    path.write_text('[store]\npartitions = ["kempner*"]\nshard = "week"\n')
    monkeypatch.setenv(settings.CONFIG_ENV, str(path))
    with pytest.raises(ScopeError) as caught:
        settings.load()
    assert str(caught.value) == "[store] shard must be \"month\" or \"year\" (got 'week')"


@pytest.mark.skipif(os.geteuid() == 0, reason="file permissions do not bind root")
def test_an_existing_file_you_cannot_write_is_refused(tmp_path):
    path = tmp_path / "part.sqlite3"
    path.write_text("")
    os.chmod(str(path), 0o444)
    assert settings.writable(str(path)) == (False, "it exists and is not writable by you")


@pytest.mark.skipif(os.geteuid() == 0, reason="file permissions do not bind root")
def test_a_new_file_in_a_directory_you_cannot_write_is_refused(tmp_path):
    locked = tmp_path / "locked"
    locked.mkdir()
    os.chmod(str(locked), 0o555)
    try:
        got = settings.writable(str(locked / "part.sqlite3"))
    finally:
        os.chmod(str(locked), 0o755)
    assert got == (False, "the directory %s is not writable by you" % locked)


def test_a_new_file_in_a_directory_you_can_write_is_accepted(tmp_path):
    assert settings.writable(str(tmp_path / "part.sqlite3")) == (True, "")
