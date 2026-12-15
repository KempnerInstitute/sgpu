import os

import pytest

from sgpu.scope.errors import ScopeError
from sgpu.store import settings


@pytest.fixture(autouse=True)
def _no_site_config(monkeypatch, tmp_path):
    monkeypatch.delenv(settings.CONFIG_ENV, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.chdir(tmp_path)


def _write(tmp_path, body):
    path = tmp_path / "store.toml"
    path.write_text(body)
    os.environ[settings.CONFIG_ENV] = str(path)
    return path


def test_there_is_no_default_partition_list():
    got = settings.load()
    assert got.partitions == ()
    with pytest.raises(ScopeError, match="no partitions to collect"):
        settings.partitions_to_collect(got)


def test_the_defaults_are_a_working_collector():
    got = settings.load(["gpu*"])
    assert settings.partitions_to_collect(got) == ("gpu*",)
    assert got.window == "2h" and got.step == 0
    assert got.max_rows > 0 and got.mode == "0644"
    assert got.collect_to == ""


def test_it_reads_what_the_file_says(tmp_path, monkeypatch):
    _write(tmp_path, '[store]\npartitions = ["kempner_h100"]\nwindow = "6h"\n'
                     'max_rows = 25000000\ncollect_to = "/n/x/s.sqlite3"\n')
    got = settings.load()
    assert got.partitions == ("kempner_h100",)
    assert got.window == "6h" and got.max_rows == 25_000_000
    assert got.collect_to == "/n/x/s.sqlite3"


def test_a_named_partition_replaces_the_configured_list(tmp_path):
    _write(tmp_path, '[store]\npartitions = ["kempner_*"]\n')
    assert settings.load(["kempner_h100"]).partitions == ("kempner_h100",)


def test_a_key_it_does_not_know_is_refused_with_the_valid_ones(tmp_path):
    _write(tmp_path, '[store]\npartiton = ["kempner"]\n')
    with pytest.raises(ScopeError) as exc:
        settings.load()
    assert "partiton" in str(exc.value) and "partitions" in str(exc.value)


@pytest.mark.parametrize("key", ["window", "settle", "min_elapsed"])
def test_a_bad_duration_fails_at_load_not_at_use(tmp_path, key):
    _write(tmp_path, '[store]\n%s = "3 hours"\n' % key)
    with pytest.raises(ScopeError):
        settings.load()


@pytest.mark.parametrize("window", ["0s", "0m", "0h", "0d"])
def test_an_archive_window_of_zero_is_refused_at_load(tmp_path, window):
    _write(tmp_path, '[store]\nwindow = "%s"\n' % window)
    with pytest.raises(ScopeError, match=r"\[store\] window must be a duration above 0"):
        settings.load()


def test_a_settle_and_a_record_floor_of_zero_stay_allowed(tmp_path):
    _write(tmp_path, '[store]\nsettle = "0s"\nmin_elapsed = "0s"\n')
    got = settings.load()
    assert (got.settle, got.min_elapsed) == ("0s", "0s")


def test_a_row_cap_of_zero_is_refused(tmp_path):
    _write(tmp_path, "[store]\nmax_rows = 0\n")
    with pytest.raises(ScopeError):
        settings.load()


@pytest.mark.parametrize("key", ["step", "max_rows"])
@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "-60", "60.5", '"60"', "true"])
def test_a_count_that_is_not_a_whole_number_in_range_is_refused_by_name(tmp_path, key, value):
    _write(tmp_path, "[store]\n%s = %s\n" % (key, value))
    with pytest.raises(ScopeError, match=r"\[store\] %s must be a whole number" % key):
        settings.load()


def test_a_step_of_zero_still_means_the_sampling_period(tmp_path):
    _write(tmp_path, "[store]\nstep = 0\n")
    assert settings.load().step == 0


def test_an_empty_partition_list_is_refused_rather_than_meaning_everything(tmp_path):
    _write(tmp_path, "[store]\npartitions = []\n")
    with pytest.raises(ScopeError) as exc:
        settings.partitions_to_collect(settings.load())
    assert "partitions" in str(exc.value)


def test_partitions_must_be_a_list_not_a_string(tmp_path):
    _write(tmp_path, '[store]\npartitions = "kempner_h100"\n')
    with pytest.raises(ScopeError):
        settings.load()


@pytest.mark.parametrize("value", [
    "{ gpu = true }", "[{ gpu = true }]", '["gpu", { h100 = { at = 1 } }]', "[1]", "[true]",
    '[""]', '["gpu", ["h100"]]',
])
def test_partitions_must_list_each_name_as_a_quoted_string(tmp_path, value):
    _write(tmp_path, "[store]\npartitions = %s\n" % value)
    with pytest.raises(ScopeError) as raised:
        settings.load()
    assert "[store] partitions must" in str(raised.value)


def test_a_partition_name_is_read_without_its_surrounding_spaces(tmp_path):
    _write(tmp_path, '[store]\npartitions = [" gpu* "]\n')
    assert settings.load().partitions == ("gpu*",)


def test_the_per_user_default_is_a_directory_under_the_data_home(monkeypatch, tmp_path):
    monkeypatch.setenv(settings.DATA_ENV, str(tmp_path / "data"))
    assert settings.default_store_path() == str(
        tmp_path / "data" / "sgpu" / settings.STORE_DIR)


def test_a_writable_directory_is_writable(tmp_path):
    assert settings.writable(str(tmp_path / "new")) == (True, "")
    assert settings.writable(str(tmp_path)) == (True, "")


def test_a_missing_directory_says_so_rather_than_failing_later(tmp_path):
    ok, why = settings.writable(str(tmp_path / "nope" / "s.sqlite3"))
    assert ok is False and "does not exist" in why


def test_a_chain_of_missing_directories_is_writable_only_when_parents_may_be_made(tmp_path):
    chain = str(tmp_path / "a" / "b" / "c")
    assert settings.writable(chain, parents=True) == (True, "")
    ok, why = settings.writable(chain)
    assert ok is False and "does not exist" in why
    assert not (tmp_path / "a").exists(), "checking made a directory"


UNWRITABLE = pytest.mark.skipif(os.geteuid() == 0, reason="root writes through a read-only mode")


@UNWRITABLE
def test_a_missing_chain_under_a_read_only_directory_is_refused(tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    site.chmod(0o555)
    try:
        ok, why = settings.writable(str(site / "a" / "b"), parents=True)
    finally:
        site.chmod(0o755)
    assert ok is False and "not writable" in why


@UNWRITABLE
def test_a_read_only_archive_is_refused_before_any_query(tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    site.chmod(0o555)
    ok, why = settings.writable(str(site))
    assert ok is False and "not writable" in why


@pytest.mark.parametrize("mode", ["0880", "8", "0o640", "1640", "4755", "-640", "+640", "",
                                  " 0640", "0_640", "rw-r-----"])
def test_a_mode_that_is_not_an_octal_permission_mode_is_refused_at_load(tmp_path, mode):
    _write(tmp_path, '[store]\nmode = "%s"\n' % mode)
    with pytest.raises(ScopeError) as raised:
        settings.load(["gpu*"])
    assert str(raised.value) == ('[store] mode must be an octal file mode from "0000" to '
                                 '"0777", such as "0640", not %r' % mode)


@pytest.mark.parametrize("mode", ["0640", "640", "0000", "0777"])
def test_an_octal_permission_mode_loads(tmp_path, mode):
    _write(tmp_path, '[store]\nmode = "%s"\n' % mode)
    assert settings.load(["gpu*"]).mode == mode


def test_the_mode_is_applied_rather_than_inherited(tmp_path):
    path = tmp_path / "series-2026-08.sqlite3"
    path.write_text("")
    path.chmod(0o600)
    settings.apply_mode(str(path), "0644")
    assert oct(path.stat().st_mode & 0o777) == "0o644"


def test_the_series_floor_defaults_to_unset(tmp_path, monkeypatch):
    _write(tmp_path, '[store]\nmin_elapsed = "0s"\n')
    assert settings.load().series_min_elapsed == ""


def test_the_two_floors_are_read_and_validated(tmp_path, monkeypatch):
    _write(tmp_path, '[store]\nmin_elapsed = "0s"\nseries_min_elapsed = "30m"\n')
    got = settings.load()
    assert (got.min_elapsed, got.series_min_elapsed) == ("0s", "30m")


def test_a_series_floor_below_the_record_floor_is_refused(tmp_path, monkeypatch):
    _write(tmp_path, '[store]\nmin_elapsed = "30m"\nseries_min_elapsed = "5m"\n')
    with pytest.raises(ScopeError) as caught:
        settings.load()
    assert "below min_elapsed" in str(caught.value)


def test_an_unparseable_series_floor_fails_at_load_not_at_use(tmp_path, monkeypatch):
    _write(tmp_path, '[store]\nseries_min_elapsed = "half an hour"\n')
    with pytest.raises(ScopeError):
        settings.load()


@pytest.mark.parametrize("value,shown", [("false", "False"), ("0", "0"), ('""', "''"),
                                         ("[]", "[]")])
def test_a_store_section_written_as_a_value_is_refused_not_defaulted(tmp_path, value, shown):
    _write(tmp_path, "store = %s\n" % value)
    with pytest.raises(ScopeError) as raised:
        settings.load(["gpu*"])
    assert str(raised.value) == "[store] must be a table, not %s" % shown


@pytest.mark.parametrize("key", ["collect_to", "parts_to", "backfill_to", "series_min_elapsed",
                                 "cluster", "mode"])
@pytest.mark.parametrize("value,shown", [("false", "False"), ("0", "0"), ("[]", "[]")])
def test_a_string_key_given_another_type_is_refused_not_read_as_unset(tmp_path, key, value,
                                                                     shown):
    _write(tmp_path, "[store]\n%s = %s\n" % (key, value))
    with pytest.raises(ScopeError) as raised:
        settings.load(["gpu*"])
    assert str(raised.value) == "[store] %s must be a string, not %s" % (key, shown)


SECRET_URL = '"https://alice:SENTINEL@prom.example.org"'


@pytest.mark.parametrize("body", [
    "store = [%s]\n",
    "[store]\ncollect_to = [%s]\n",
    "[store]\ncollect_to = { at = %s }\n",
    "[store]\nwindow = %s\n",
    "[store]\nsettle = %s\n",
    "[store]\nstep = %s\n",
    "[store]\nshard = %s\n",
    "[store]\nmode = %s\n",
    '[store]\n"alice:SENTINEL@prom.example.org" = 1\n',
])
def test_a_refused_store_value_never_repeats_a_credential(tmp_path, body):
    _write(tmp_path, body.replace("%s", SECRET_URL))
    with pytest.raises(ScopeError) as raised:
        settings.load(["gpu*"])
    assert "SENTINEL" not in str(raised.value).upper()
