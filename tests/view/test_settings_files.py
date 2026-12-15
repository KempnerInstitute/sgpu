import os

import pytest

from sgpu.view import settings
from tests.digits import spelled


def _config(tmp_path, text):
    path = tmp_path / "view.toml"
    path.write_text(text)
    return str(path)


def _select(**given):
    return settings.selection_from_args(settings.ShowArgs(**given))


def _user_config_dir():
    return os.path.join(os.environ["XDG_CONFIG_HOME"], "sgpu")


def test_the_search_starts_in_the_checkout_and_ends_in_the_user_config(tmp_path, monkeypatch):
    checkout = str(tmp_path / "checkout")
    monkeypatch.setattr(settings, "repo_root", lambda: checkout)
    assert settings.config_search_paths() == (
        os.path.join(checkout, "configfiles", "view.toml"),
        os.path.join(checkout, "view.toml"),
        os.path.join(_user_config_dir(), "view.toml"))


def test_each_old_config_name_is_paired_with_the_name_that_replaced_it(tmp_path, monkeypatch):
    user = os.environ["XDG_CONFIG_HOME"]
    assert settings.legacy_config_pairs() == (
        (os.path.join(user, "gpuviz", "config.toml"), os.path.join(user, "sgpu", "view.toml")),)
    checkout = str(tmp_path / "checkout")
    monkeypatch.setattr(settings, "repo_root", lambda: checkout)
    assert settings.legacy_config_pairs()[0] == (os.path.join(checkout, "config.toml"),
                                                 os.path.join(checkout, "view.toml"))


def test_a_named_config_that_exists_is_used(tmp_path):
    path = _config(tmp_path, '[view]\nwindow = "2h"\n')
    assert settings.find_config(path) == path
    assert settings.view_settings(path).window == "2h"


def test_without_a_named_config_the_first_file_found_is_used(monkeypatch):
    monkeypatch.delenv(settings.ENV_CONFIG)
    assert settings.find_config() == ""
    assert settings.load() == {}
    os.makedirs(_user_config_dir())
    found = os.path.join(_user_config_dir(), "view.toml")
    with open(found, "w") as handle:
        handle.write('[select]\npartition = "kempner_h100"\n')
    assert settings.find_config() == found
    assert settings.select_settings().partition == "kempner_h100"


def test_reading_a_config_without_a_toml_parser_says_what_to_install(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "_toml", None)
    with pytest.raises(settings.ConfigError) as caught:
        settings.load(_config(tmp_path, "[view]\n"))
    assert "pip install tomli" in str(caught.value)


@pytest.mark.skipif(os.geteuid() == 0, reason="file permissions do not bind root")
def test_a_config_that_cannot_be_read_is_a_config_error(tmp_path):
    path = _config(tmp_path, "[view]\n")
    os.chmod(path, 0)
    try:
        with pytest.raises(settings.ConfigError) as caught:
            settings.load(path)
    finally:
        os.chmod(path, 0o644)
    assert str(caught.value).startswith("cannot read %s: " % path)


def test_a_config_that_does_not_parse_is_a_config_error(tmp_path):
    path = _config(tmp_path, '[view\nwindow = "2h"\n')
    with pytest.raises(settings.ConfigError) as caught:
        settings.load(path)
    assert str(caught.value).startswith("cannot parse %s: " % path)


def test_a_section_that_is_not_a_table_is_refused(tmp_path):
    path = _config(tmp_path, "view = 3\n")
    with pytest.raises(settings.ConfigError) as caught:
        settings.view_settings(path)
    assert str(caught.value) == "[view] must be a table, not int"


def test_a_configured_mode_must_be_running_or_finished(tmp_path, monkeypatch):
    monkeypatch.setenv(settings.ENV_CONFIG, _config(tmp_path, '[select]\nmode = "sometimes"\n'))
    monkeypatch.setenv("USER", "someone")
    with pytest.raises(settings.ConfigError) as caught:
        _select()
    assert "[select] mode must be 'running' or 'finished', not 'sometimes'" in str(caught.value)


@pytest.mark.parametrize("table,key", [("view", "all_metrics"), ("select", "all_users")])
@pytest.mark.parametrize("value,shown", [('"false"', "'false'"), ('""', "''"), ("0", "0"),
                                         ("1", "1")])
def test_a_boolean_key_takes_only_true_or_false(tmp_path, monkeypatch, capsys, table, key,
                                                value, shown):
    from sgpu import cli as root

    def fetched(request, cfg, timeout, workers, specs, step, options, out=None):
        raise AssertionError("a refused file reached the series fetch")

    monkeypatch.setattr("sgpu.scope.select.emit_timeseries", fetched)
    path = _config(tmp_path, "[%s]\n%s = %s\n" % (table, key, value))
    for argv in (["view", "config", "-c", path], ["view", "--outline", "-c", path]):
        assert root.main(argv) == 2, argv
        assert ("view: [%s] %s must be true or false, not %s" % (table, key, shown)
                in capsys.readouterr().err), argv


@pytest.mark.parametrize("table,key", [("view", "window"), ("select", "mode"),
                                       ("select", "partition"), ("select", "min_elapsed")])
@pytest.mark.parametrize("value,shown", [("false", "False"), ("0", "0"), ("[]", "[]")])
def test_a_string_key_given_another_type_is_refused_not_read_as_unset(
        tmp_path, monkeypatch, capsys, table, key, value, shown):
    from sgpu import cli as root

    def fetched(request, cfg, timeout, workers, specs, step, options, out=None):
        raise AssertionError("a refused file reached the series fetch")

    monkeypatch.setattr("sgpu.scope.select.emit_timeseries", fetched)
    monkeypatch.setenv("USER", "someone")
    path = _config(tmp_path, "[%s]\n%s = %s\n" % (table, key, value))
    for argv in (["view", "config", "-c", path], ["view", "--outline", "-c", path]):
        assert root.main(argv) == 2, argv
        assert ("view: [%s] %s must be a string, not %s" % (table, key, shown)
                in capsys.readouterr().err), argv


@pytest.mark.parametrize("table,key", [("view", "step"), ("select", "workers")])
@pytest.mark.parametrize("value,shown", [("1.5", "1.5"), ("0.5", "0.5"), ("30.0", "30.0"),
                                         ("true", "True"), ('"8"', "'8'")])
def test_an_integer_key_takes_only_a_whole_number(tmp_path, monkeypatch, capsys, table, key,
                                                  value, shown):
    from sgpu import cli as root

    def fetched(request, cfg, timeout, workers, specs, step, options, out=None):
        raise AssertionError("a refused file reached the series fetch")

    monkeypatch.setattr("sgpu.scope.select.emit_timeseries", fetched)
    monkeypatch.setenv("USER", "someone")
    path = _config(tmp_path, "[%s]\n%s = %s\n" % (table, key, value))
    for argv in (["view", "config", "-c", path], ["view", "--outline", "-c", path]):
        assert root.main(argv) == 2, argv
        assert ("view: [%s] %s must be a whole number, 0 or more, not %s" % (table, key, shown)
                in capsys.readouterr().err), argv


def test_whole_numbers_are_read_and_a_fractional_timeout_still_is(tmp_path, monkeypatch):
    monkeypatch.setenv("USER", "someone")
    got = _select(config=_config(tmp_path, "[view]\nstep = 30\n"
                                           "[select]\nworkers = 3\ntimeout = 2.5\n"))
    assert (got.step, got.workers, got.timeout) == (30, 3, 2.5)


@pytest.mark.parametrize("text,expected", [("", False), ("all_users = true\n", True),
                                           ("all_users = false\n", False)])
def test_a_boolean_key_may_be_unset_or_a_toml_boolean(tmp_path, monkeypatch, text, expected):
    monkeypatch.setenv("USER", "someone")
    assert _select(config=_config(tmp_path, "[select]\n" + text)).all_users is expected


@pytest.mark.parametrize("raw", spelled("30") + spelled("30.5"), ids=ascii)
def test_a_step_from_the_environment_in_digits_other_than_ascii_is_no_number(monkeypatch, raw):
    monkeypatch.setenv("USER", "someone")
    monkeypatch.setenv("SGPU_VIEW_STEP", raw)
    with pytest.raises(settings.ConfigError) as caught:
        _select()
    assert str(caught.value) == "$SGPU_VIEW_STEP: %r is not a number" % raw


@pytest.mark.parametrize("start", spelled("5m"), ids=ascii)
def test_a_start_in_digits_other_than_ascii_is_not_taken_for_a_duration(monkeypatch, start):
    monkeypatch.setenv("USER", "someone")
    assert _select(starttime=start).starttime == start


def test_a_step_from_the_environment_is_read_as_a_number(monkeypatch):
    monkeypatch.setenv("USER", "someone")
    monkeypatch.setenv("SGPU_VIEW_STEP", "30")
    assert _select().step == 30
    monkeypatch.setenv("SGPU_VIEW_STEP", "often")
    with pytest.raises(settings.ConfigError) as caught:
        _select()
    assert str(caught.value).startswith("$SGPU_VIEW_STEP: ")
    assert _select(step=15).step == 15


@pytest.mark.parametrize("raw,shown", [("-5", "-5"), ("nan", "nan"), ("inf", "inf"),
                                       ("-inf", "-inf"), ("1e999", "inf"), ("0.5", "0.5"),
                                       ("30.5", "30.5"), ("30.0", "30.0"), ("1e2", "100.0")])
def test_a_step_from_the_environment_follows_the_rules_of_the_file_key(monkeypatch, raw, shown):
    monkeypatch.setenv("USER", "someone")
    monkeypatch.setenv("SGPU_VIEW_STEP", raw)
    with pytest.raises(settings.ConfigError) as caught:
        _select()
    assert str(caught.value) == "$SGPU_VIEW_STEP must be a whole number, 0 or more, not %s" % shown


@pytest.mark.parametrize("value", [-5, 1.5, 30.0, True])
def test_a_step_flag_follows_the_rules_of_the_file_key(monkeypatch, value):
    monkeypatch.setenv("USER", "someone")
    with pytest.raises(settings.ConfigError) as caught:
        _select(step=value)
    assert str(caught.value) == "--step must be a whole number, 0 or more, not %r" % value


def test_a_step_flag_of_zero_still_overrides_the_variable(monkeypatch):
    monkeypatch.setenv("USER", "someone")
    monkeypatch.setenv("SGPU_VIEW_STEP", "-5")
    assert _select(step=0).step is None, "a flag of 0 still overrides the variable"


def test_without_user_set_the_login_name_bounds_a_bare_selection(monkeypatch):
    monkeypatch.delenv("USER", raising=False)
    monkeypatch.setattr("getpass.getuser", lambda: "bob")
    assert _select().user == "bob"


def test_a_login_name_that_cannot_be_found_is_a_config_error(monkeypatch):
    def nobody():
        raise OSError("no login name")

    monkeypatch.delenv("USER", raising=False)
    monkeypatch.setattr("getpass.getuser", nobody)
    with pytest.raises(settings.ConfigError) as caught:
        _select()
    assert "-u/--user" in str(caught.value)
