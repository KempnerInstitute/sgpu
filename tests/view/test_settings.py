import pathlib

import pytest

from sgpu.view import settings

REFERENCE = pathlib.Path(__file__).resolve().parents[2] / "docs" / "configuration.md"

_REAL_REPO_ROOT = settings.repo_root


def test_precedence_is_flag_then_env_then_config_then_default(monkeypatch):
    monkeypatch.setenv("SGPU_VIEW_T", "from-env")
    assert settings.picked("from-flag", "SGPU_VIEW_T", "from-config", "default") == (
        "from-flag", settings.FLAG)
    assert settings.picked(None, "SGPU_VIEW_T", "from-config", "default") == (
        "from-env", "$SGPU_VIEW_T")
    monkeypatch.delenv("SGPU_VIEW_T")
    assert settings.picked(None, "SGPU_VIEW_T", "from-config", "default") == (
        "from-config", settings.FILE)
    assert settings.picked(None, "SGPU_VIEW_T", None, "default") == ("default", settings.DEFAULT)
    assert settings.picked("", "SGPU_VIEW_T", None, "default") == ("default", settings.DEFAULT)


def test_a_config_named_explicitly_must_exist(tmp_path):
    with pytest.raises(settings.ConfigError) as caught:
        settings.find_config(str(tmp_path / "absent.toml"))
    assert "not found" in str(caught.value)


def test_an_env_var_naming_a_missing_file_is_an_error_too(monkeypatch, tmp_path):
    monkeypatch.setenv("SGPU_VIEW_CONFIG", str(tmp_path / "gone.toml"))
    with pytest.raises(settings.ConfigError):
        settings.find_config()


def test_an_unknown_setting_names_the_valid_ones(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text('[view]\nwindwo = "1h"\n')
    monkeypatch.setenv("SGPU_VIEW_CONFIG", str(path))
    settings.clear_cache()
    with pytest.raises(settings.ConfigError) as caught:
        settings.view_settings()
    message = str(caught.value)
    assert "windwo" in message and "window" in message


def test_a_good_config_loads(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text('[view]\nwindow = "2h"\nall_metrics = true\n'
                    '[select]\npartition = "kempner_h100"\nmin_elapsed = "30m"\n')
    monkeypatch.setenv("SGPU_VIEW_CONFIG", str(path))
    settings.clear_cache()
    assert settings.view_settings().window == "2h"
    assert settings.view_settings().all_metrics is True
    assert settings.select_settings().partition == "kempner_h100"


@pytest.mark.parametrize("table, key, kind", [("select", "timeout", "a finite number"),
                                              ("select", "workers", "a whole number"),
                                              ("view", "step", "a whole number")])
@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "-1"])
def test_a_number_that_is_negative_or_not_finite_is_refused_by_name(tmp_path, monkeypatch,
                                                                    table, key, kind, value):
    path = tmp_path / "config.toml"
    path.write_text("[%s]\n%s = %s\n" % (table, key, value))
    monkeypatch.setenv("SGPU_VIEW_CONFIG", str(path))
    settings.clear_cache()
    with pytest.raises(settings.ConfigError, match=r"\[%s\] %s must be %s, 0 or more" % (
            table, key, kind)):
        settings.section(settings.load(), table, settings.SECTIONS[table])


@pytest.mark.parametrize("text", ["nan", "inf", "-inf", "infs", "1e999m"])
def test_a_duration_that_is_not_finite_is_refused(text):
    with pytest.raises(ValueError, match="not a duration"):
        settings.parse_duration(text)


@pytest.mark.parametrize("text", ["1e308d", "1e300s", "1e6h", "36501d"])
def test_a_duration_longer_than_any_window_is_refused(text):
    with pytest.raises(ValueError, match="duration too long: %r" % text):
        settings.parse_duration(text)


def test_the_longest_duration_is_accepted():
    assert settings.parse_duration("36500d") == 36500 * 86400


def test_durations_match_the_spellings_jobscope_accepts():
    assert settings.parse_duration("90") == 90
    assert settings.parse_duration("30m") == 1800
    assert settings.parse_duration("2h") == 7200
    assert settings.parse_duration("1d") == 86400
    for bad in ("", "soon", "-1h"):
        with pytest.raises(ValueError):
            settings.parse_duration(bad)


def test_the_repo_root_is_found_by_layout_not_by_a_git_marker(tmp_path, monkeypatch):
    clone = tmp_path / "clone"
    (clone / "src" / "sgpu" / "view").mkdir(parents=True)
    (clone / "pyproject.toml").write_text("[project]\nname = 'sgpu'\n")
    monkeypatch.setattr(settings, "__file__", str(clone / "src" / "sgpu" / "view" / "settings.py"))
    assert _REAL_REPO_ROOT() == str(clone)
    copied = tmp_path / "copied" / "settings.py"
    copied.parent.mkdir()
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(settings, "__file__", str(copied))
    assert _REAL_REPO_ROOT() is None


def _mode(**kw):
    sel = settings.selection_from_args(settings.ShowArgs(**kw))
    return sel.mode, sel.explicit_mode


def test_a_window_flag_still_implies_finished_under_show():
    assert _mode(days=2) == ("finished", False)
    assert _mode(lastn=5) == ("finished", False)
    assert _mode(starttime="2026-08-01") == ("finished", False)


def test_a_named_running_refuses_the_window_implication_rather_than_ignoring_it():
    with pytest.raises(settings.ConfigError, match="cannot apply to running jobs"):
        _mode(mode="running", days=2)


def test_a_named_finished_keeps_every_flag_that_selects_finished_jobs():
    assert _mode(mode="finished", finished=True, lastn=5, state="completed") == ("finished", True)


def test_a_named_finished_is_finished_with_no_flags_at_all():
    assert _mode(mode="finished", partition="kempner_h100") == ("finished", True)


def test_show_infers_and_says_so():
    assert _mode() == ("running", False)
    assert _mode(finished=True) == ("finished", False)


def test_the_flag_and_the_subcommand_agree():
    assert _mode(finished=True)[0] == _mode(mode="finished")[0]


@pytest.mark.parametrize("raw,expected", [("0", False), ("no", False), ("off", False),
                                          ("1", True), ("true", True), ("YES", True)])
def test_a_boolean_view_variable_reads_its_value_rather_than_its_presence(raw, expected,
                                                                          monkeypatch):
    from sgpu.view import settings as view_settings

    monkeypatch.setenv("SGPU_VIEW_ALL_METRICS", raw)
    assert view_settings.picked(None, "SGPU_VIEW_ALL_METRICS", None, False,
                                coerce=view_settings._truthy)[0] is expected


@pytest.mark.parametrize("variable", ["SGPU_VIEW_ALL_METRICS", "SGPU_VIEW_ALL_USERS"])
def test_the_reference_gives_the_values_a_boolean_variable_reads(variable):
    text = " ".join(REFERENCE.read_text().split())
    assert ("Environment: `%s`. `1`, `true`, `yes` and `on`, in any case, turn it on; any other "
            "non-empty value, such as `0` or `false`, turns it off, also when the file turns it "
            "on. An empty variable overrides nothing." % variable) in text
    assert all(settings._truthy(word) for word in ("1", "true", "yes", "on", "TRUE", "On"))
    assert not any(settings._truthy(word) for word in ("0", "false", "no", "off", "enabled"))


@pytest.mark.parametrize("variable,table,key", [
    ("SGPU_VIEW_ALL_METRICS", "view", "all_metrics"),
    ("SGPU_VIEW_ALL_USERS", "select", "all_users"),
])
def test_a_boolean_variable_overrides_the_file_only_when_it_is_not_empty(
        tmp_path, monkeypatch, variable, table, key):
    monkeypatch.setenv("USER", "someone")
    path = tmp_path / "view.toml"
    path.write_text("[%s]\n%s = true\n" % (table, key))
    args = settings.ShowArgs(config=str(path))
    monkeypatch.setenv(variable, "false")
    assert getattr(settings.selection_from_args(args), key) is False
    monkeypatch.setenv(variable, "")
    assert getattr(settings.selection_from_args(args), key) is True


SECRET_URL = '"https://alice:SENTINEL@prom.example.org"'


@pytest.mark.parametrize("body", [
    "[view]\nwindow = [%s]\n",
    "[view]\nall_metrics = %s\n",
    "[view]\nstep = %s\n",
    "[view]\nwindow = %s\n",
    "[select]\nmode = %s\n",
    "[select]\nmin_elapsed = %s\n",
    "[select]\ntimeout = { at = %s }\n",
    '[select]\n"alice:SENTINEL@prom.example.org" = 1\n',
])
def test_a_refused_view_value_never_repeats_a_credential(tmp_path, monkeypatch, body):
    monkeypatch.setenv("USER", "someone")
    path = tmp_path / "view.toml"
    path.write_text(body.replace("%s", SECRET_URL))
    with pytest.raises(settings.ConfigError) as raised:
        settings.selection_from_args(settings.ShowArgs(config=str(path)))
    assert "SENTINEL" not in str(raised.value).upper()


def test_a_variable_that_is_not_a_number_is_refused_without_its_credential(monkeypatch):
    monkeypatch.setenv("SGPU_VIEW_STEP", "https://alice:SENTINEL@prom.example.org")
    with pytest.raises(settings.ConfigError) as raised:
        settings.effective("view")
    assert "SENTINEL" not in str(raised.value).upper()
