import io
import json
import os
import re

import pytest

from sgpu.sweep import cli, config_cmd, email_user, kill_jobs, oauth_mail, operator_gate, settings
from tests.imported import LIGHT_SCOPE, imported_modules, scope_modules


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in ("SGPU_SWEEP_CONFIG", "SGPU_SWEEP_NEVER_KILL", "SGPU_SWEEP_MAX_KILLS",
                 "SGPU_SWEEP_BASE", "SGPU_SWEEP_NOLOCK", "SGPU_SWEEP_RECIPIENTS",
                 "SGPU_SWEEP_MAIL_DOMAIN", "SGPU_SWEEP_MAIL_FROM",
                 email_user.TEST_EMAIL_ENV, "SGPU_SWEEP_SENDMAIL",
                 email_user.TRANSPORT_ENV, email_user.CREDENTIALS_ENV,
                 email_user.CACHE_ENV,
                 oauth_mail.TENANT_ENV, oauth_mail.CLIENT_ENV, oauth_mail.SECRET_ENV):
        monkeypatch.delenv(name, raising=False)
    settings._CONFIG_CACHE.clear()
    yield
    settings._CONFIG_CACHE.clear()


def _config(tmp_path, monkeypatch, text):
    path = tmp_path / "config.toml"
    path.write_text(text)
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(path))
    settings._CONFIG_CACHE.clear()
    return str(path)


def test_no_config_anywhere_is_not_an_error(monkeypatch, tmp_path):
    monkeypatch.delenv("SGPU_SWEEP_CONFIG", raising=False)
    searched = (str(tmp_path / "sweep.toml"), str(tmp_path / "none" / "sweep.toml"))
    monkeypatch.setattr(settings, "config_search_paths", lambda: searched)
    assert settings.find_config() == ""
    assert settings.config() == {}


@pytest.mark.parametrize("find,searched", [("find_config", "config_search_paths"),
                                           ("find_health_config", "health_config_paths")])
def test_a_config_file_that_cannot_be_looked_up_is_not_passed_over(tmp_path, monkeypatch,
                                                                   stat_fails, find, searched):
    monkeypatch.delenv(settings.CONFIG_ENV, raising=False)
    monkeypatch.delenv(settings.HEALTH_CONFIG_ENV, raising=False)
    first, second = tmp_path / "first.toml", tmp_path / "second.toml"
    second.write_text("")
    monkeypatch.setattr(settings, searched, lambda: (str(first), str(second)))
    stat_fails(first)
    with pytest.raises(settings.ConfigError, match="cannot look up %s: Input/output error"
                       % re.escape(str(first))):
        getattr(settings, find)()


def test_a_named_config_that_is_missing_is_an_error(monkeypatch, tmp_path):
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(tmp_path / "absent.toml"))
    with pytest.raises(settings.ConfigError):
        settings.find_config()
    with pytest.raises(settings.ConfigError):
        settings.find_config(str(tmp_path / "also-absent.toml"))


def test_the_environment_names_the_file(tmp_path, monkeypatch):
    path = _config(tmp_path, monkeypatch, '[kill]\nmax_kills = 3\n')
    assert settings.find_config() == path
    assert settings.config()["kill"]["max_kills"] == 3


def test_an_explicit_path_beats_the_environment(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[kill]\nmax_kills = 3\n')
    other = tmp_path / "other.toml"
    other.write_text('[kill]\nmax_kills = 9\n')
    assert settings.config(str(other))["kill"]["max_kills"] == 9


def test_an_unknown_key_is_refused_and_names_the_valid_ones():
    with pytest.raises(settings.ConfigError) as caught:
        settings.section({"kill": {"nevr_kill": ["x"]}}, "kill",
                             kill_jobs.KillSettings)
    message = str(caught.value)
    assert "nevr_kill" in message and "never_kill" in message and "max_kills" in message


def test_a_missing_section_is_the_defaults():
    kill = settings.section({}, "kill", kill_jobs.KillSettings)
    assert kill.never_kill == [] and kill.max_kills == kill_jobs.DEFAULT_MAX_KILLS


def test_flag_beats_environment_beats_file_beats_default(monkeypatch):
    assert settings.pick("flag", "E", "file", "default") == "flag"
    monkeypatch.setenv("E", "env")
    assert settings.pick(None, "E", "file", "default") == "env"
    monkeypatch.delenv("E")
    assert settings.pick(None, "E", "file", "default") == "file"
    assert settings.pick(None, "E", None, "default") == "default"


def test_zero_counts_as_given_but_empty_does_not():
    assert settings.pick(0, "E", 20) == 0
    assert settings.pick("", "E", "file") == "file"
    assert settings.pick([], "E", ["file"]) == ["file"]


def test_never_kill_reads_as_a_list_from_the_file(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[kill]\nnever_kill = ["a", "b"]\n')
    assert kill_jobs.never_kill() == ["a", "b"]


def test_never_kill_from_the_environment_adds_to_the_file(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[kill]\nnever_kill = ["from-file"]\n')
    monkeypatch.setenv("SGPU_SWEEP_NEVER_KILL", "from-env, and-this")
    assert kill_jobs.never_kill() == ["from-file", "from-env", "and-this"]


def test_a_partitions_never_kill_adds_to_the_kill_list(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[kill]\nnever_kill = ["everywhere"]\n'
                                   '[kill.gpu]\nnever_kill = ["here"]\n'
                                   '[kill.only]\npartitions = ["gpu", "cpu"]\n')
    assert kill_jobs.kill_gate("gpu").blocks(partition="gpu", user="here")
    assert kill_jobs.kill_gate("gpu").blocks(partition="gpu", user="everywhere")
    assert not kill_jobs.kill_gate("cpu").blocks(partition="cpu", user="here")


def test_max_kills_comes_from_the_file_when_no_flag_is_given(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[kill]\nmax_kills = 3\n')
    assert kill_jobs.kill_settings().max_kills == 3
    monkeypatch.setenv("SGPU_SWEEP_MAX_KILLS", "5")
    assert int(settings.pick(None, "SGPU_SWEEP_MAX_KILLS",
                                kill_jobs.kill_settings().max_kills, coerce=int)) == 5


def test_the_base_directory_follows_the_same_order(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[paths]\nbase = "/from/file"\n')
    assert settings.base_dir() == "/from/file"
    monkeypatch.setenv("SGPU_SWEEP_BASE", "/from/env")
    assert settings.base_dir() == "/from/env"


def test_nolock_can_be_forced_from_the_file(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[store]\nnolock = true\n')
    assert settings.needs_nolock("/tmp/anywhere.sqlite3") is True
    _config(tmp_path, monkeypatch, '[store]\nnolock = false\n')
    monkeypatch.setenv("SGPU_NOLOCK_PATHS", "/scratch")
    assert settings.needs_nolock("/scratch/x/idle.sqlite3") is False


@pytest.mark.parametrize("value", ['"false"', '"true"', '""', "0", "1", "0.0"])
def test_a_nolock_that_is_not_a_boolean_is_refused(tmp_path, monkeypatch, value):
    _config(tmp_path, monkeypatch, "[store]\nnolock = %s\n" % value)
    with pytest.raises(settings.ConfigError) as caught:
        settings.needs_nolock("/scratch/x/idle.sqlite3")
    assert str(caught.value).startswith("[store] nolock must be true or false, not ")


def test_sweep_config_refuses_a_quoted_false_nolock(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch, '[store]\nnolock = "false"\n')
    assert cli.main(["config"]) == 2
    assert "[store] nolock must be true or false, not 'false'" in capsys.readouterr().err


@pytest.mark.parametrize("text,said", [
    ("[sweep]\nmin_idle = {}\n", "[sweep] min_idle must be a string, not a table"),
    ("[sweep]\nwindow = \"0s\"\n",
     "[sweep] window must be a duration above 0 such as \"6h\", not '0s'"),
    ("[sweep]\nwindow = \"99999999999999999999d\"\n",
     "[sweep] window must be a duration above 0 such as \"6h\", not '99999999999999999999d'"),
    ("[sweep]\nmin_idle = \"1e308d\"\n",
     "[sweep] min_idle must be a duration such as \"60m\", not '1e308d'"),
    ("[sweep]\nworkers = 0\n", "[sweep] workers must be a whole number, 1 or more, not 0"),
    ("[sweep]\nmin_idel = \"3h\"\n", "[sweep] does not know min_idel. Valid keys: "),
])
@pytest.mark.parametrize("argv", [["config"], ["config", "show"]])
def test_sweep_config_refuses_a_sweep_value_a_sweep_would_refuse(tmp_path, monkeypatch, capsys,
                                                                 text, said, argv):
    _config(tmp_path, monkeypatch, text)
    assert cli.main(argv) == 2
    printed = capsys.readouterr()
    assert "sweep: " + said in printed.err
    assert "[sweep]\n" not in printed.out


def _plan(monkeypatch, chosen):
    from types import SimpleNamespace

    from sgpu.sweep import sweep
    monkeypatch.setattr(sweep, "_options", lambda cfg, window, verify: None)
    cfg = SimpleNamespace(defaults=SimpleNamespace(verdict_window="3h", workers=1, timeout=1.0),
                          metrics=SimpleNamespace(timeseries=[]))
    return sweep.plan_for(chosen, SimpleNamespace(dry_run=False), cfg)


@pytest.mark.parametrize("given,rule", [({}, "all"), ({"idle_gpus": "any"}, "any"),
                                        ({"idle_gpus": "all"}, "all")])
def test_idle_gpus_loads_and_the_plan_carries_it(monkeypatch, given, rule):
    from sgpu.sweep import sweep
    chosen = sweep.settings_of({"sweep": given})
    assert chosen.idle_gpus == rule
    assert _plan(monkeypatch, chosen).idle_gpus == rule


@pytest.mark.parametrize("value,shown", [("some", "'some'"), ("", "''"), (True, "True"),
                                         (1, "1")])
def test_an_idle_gpus_that_is_not_all_or_any_is_refused(value, shown):
    from sgpu.sweep import sweep
    with pytest.raises(settings.ConfigError) as caught:
        sweep.settings_of({"sweep": {"idle_gpus": value}})
    assert str(caught.value) == '[sweep] idle_gpus must be "all" or "any", not %s' % shown


@pytest.mark.parametrize("text,shown", [("", '-> "all"'), ('idle_gpus = "any"\n', "any")])
def test_config_show_prints_idle_gpus(tmp_path, monkeypatch, capsys, text, shown):
    _config(tmp_path, monkeypatch, "[sweep]\n" + text)
    assert cli.main(["config", "show"]) == 0
    line = [ln for ln in capsys.readouterr().out.splitlines() if "idle_gpus" in ln]
    assert len(line) == 1 and shown in line[0]


def test_the_recipients_file_is_relative_to_the_config_that_names_it(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[mail]\nrecipients_file = "who.toml"\n')
    (tmp_path / "who.toml").write_text('alice = "alice@example.edu"\n')
    assert email_user.recipients_path() == str(tmp_path / "who.toml")
    assert email_user.load_recipients() == {"alice": "alice@example.edu"}


def test_mail_settings_come_from_the_file(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[mail]\ndomain = "x.edu"\n'
                                   'from_address = "sweep@x.edu"\ntest_email = "me@x.edu"\n')
    assert email_user.address_for("bob", {}) == "bob@x.edu"
    assert email_user.redirect_to() == "me@x.edu"
    message = email_user.compose({"user": "bob", "jobs": 1, "partitions": [
        {"partition": "gpu", "jobs": [{"jobid": "1", "name": "t", "summary": ""}]}]},
        "bob@x.edu", "B1")
    assert message["From"] == "sweep@x.edu"


def test_the_environment_still_overrides_the_mail_file(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[mail]\ndomain = "file.edu"\n')
    monkeypatch.setenv("SGPU_SWEEP_MAIL_DOMAIN", "env.edu")
    assert email_user.address_for("bob", {}) == "bob@env.edu"


def test_oauth_is_the_transport_nobody_has_to_configure(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, "")
    assert email_user.transport() == "oauth"


def test_the_file_and_then_the_environment_choose_the_transport(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[mail]\ntransport = "sendmail"\n')
    assert email_user.transport() == "sendmail"
    monkeypatch.setenv(email_user.TRANSPORT_ENV, "OAuth")
    assert email_user.transport() == "oauth"


def test_a_transport_nobody_defined_is_refused_rather_than_guessed(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[mail]\ntransport = "smtp"\n')
    with pytest.raises(settings.ConfigError) as raised:
        email_user.transport()
    assert "smtp" in str(raised.value) and "oauth" in str(raised.value)


def test_the_credentials_file_is_relative_to_the_config_that_names_it(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[mail]\noauth_credentials = "secret.toml"\n')
    assert email_user.oauth_credentials_path() == str(tmp_path / "secret.toml")


def test_the_token_cache_is_relative_to_the_config_that_names_it(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[mail]\noauth_token_cache = "o365-token.json"\n')
    assert email_user.oauth_cache_path() == str(tmp_path / "o365-token.json")


def test_no_token_cache_is_configured_by_default(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, "[mail]\n")
    assert email_user.oauth_cache_path() == ""


def test_a_nested_sub_table_fills_a_field_not_a_partition(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[kill.only]\npartitions = ["a"]\n')
    assert kill_jobs.kill_settings().only.partitions == ["a"]
    assert kill_jobs.kill_settings("only").only.partitions == ["a"]


def test_a_partition_override_still_layers_over_the_scalars(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch,
            '[kill]\nmax_kills = 9\n[kill.rtx]\nmax_kills = 2\n[kill.never]\nusers = ["x"]\n')
    assert kill_jobs.kill_settings().max_kills == 9
    assert kill_jobs.kill_settings("rtx").max_kills == 2
    assert kill_jobs.kill_settings("rtx").never.users == ["x"]


def test_a_bad_key_inside_only_names_that_sub_table(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[kill.only]\nmax_kills = 3\n')
    with pytest.raises(settings.ConfigError) as raised:
        kill_jobs.kill_settings()
    said = str(raised.value)
    assert "[kill.only]" in said and "partitions" in said and "users" in said


def test_a_per_partition_nested_table_is_refused(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[kill.rtx]\nnever = {users = ["x"]}\n')
    with pytest.raises(settings.ConfigError) as raised:
        kill_jobs.kill_settings("rtx")
    assert "not supported" in str(raised.value)


def test_an_empty_kill_allowlist_permits_no_cancellation(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[kill.only]\n')
    assert "permits nothing" in kill_jobs.kill_gate().blocks(partition="anything", user="anyone")


def test_an_unset_kill_allowlist_permits_no_cancellation_either(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, "[kill]\nmax_kills = 5\n")
    assert "permits nothing" in kill_jobs.kill_gate().blocks(partition="gpu", user="alice")


def test_an_empty_mail_allowlist_restricts_nothing(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[mail.only]\n')
    assert email_user.mail_gate().blocks(partition="anything", user="anyone") is None


def test_never_wins_over_only(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch,
            '[kill.only]\nusers = ["alice"]\n[kill.never]\nusers = ["alice"]\n')
    assert "[kill.never]" in kill_jobs.kill_gate().blocks(user="alice")


def test_the_flat_never_kill_folds_into_never(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch,
            '[kill]\nnever_kill = ["lab"]\n[kill.never]\nusers = ["x"]\n')
    gate = kill_jobs.kill_gate()
    assert gate.blocks(user="lab") and gate.blocks(account="lab")
    assert gate.blocks(user="x"), "the nested list still works beside it"


def test_a_whitespace_padded_name_is_an_error_not_a_silent_miss(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[kill.never]\nusers = ["  "]\n')
    with pytest.raises(settings.ConfigError) as raised:
        kill_jobs.kill_settings()
    assert "matches nothing" in str(raised.value)


@pytest.mark.parametrize("stage", ["kill", "mail"])
@pytest.mark.parametrize("table", ["only", "never"])
@pytest.mark.parametrize("key", ["partitions", "accounts", "users"])
@pytest.mark.parametrize("value", ['"alice"', '""', "5", "true", '[["alice"]]', "[1]", "{}"])
def test_a_selector_that_is_not_a_list_of_names_is_refused(tmp_path, monkeypatch, stage, table,
                                                           key, value):
    _config(tmp_path, monkeypatch, "[%s.%s]\n%s = %s\n" % (stage, table, key, value))
    load = kill_jobs.kill_settings if stage == "kill" else email_user.mail_settings
    with pytest.raises(settings.ConfigError) as raised:
        load()
    assert "[%s.%s] %s must" % (stage, table, key) in str(raised.value)


def test_a_never_list_written_as_a_string_is_refused_rather_than_split(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[kill.only]\npartitions = ["gpu"]\n'
                                   '[kill.never]\nusers = "alice"\n')
    with pytest.raises(settings.ConfigError) as raised:
        kill_jobs.kill_gate("gpu")
    assert str(raised.value) == ("[kill.never] users must be a list, such as "
                                 "users = [\"name\"], not 'alice'")


@pytest.mark.parametrize("text,said", [
    ('[kill]\nnever_kill = "alice"\n', "[kill] never_kill must be a list"),
    ('[kill.gpu]\nnever_kill = "alice"\n', "[kill.gpu] never_kill must be a list"),
    ('[kill]\nnever_kill = [5]\n', "[kill] never_kill must list each entry as a quoted string"),
    ('[kill]\nlabels = "wasteful"\n', "[kill] labels must be a list"),
    ('[kill]\nlabels = [""]\n', "[kill] an empty name in labels matches nothing"),
    ('[kill]\nmax_kills = "5"\n', "[kill] max_kills must be a whole number"),
    ('[kill]\nmax_kills = -1\n', "[kill] max_kills must be a whole number"),
    ('[kill]\nmax_kills = true\n', "[kill] max_kills must be a whole number"),
    ('[kill]\nmax_kills = 2.5\n', "[kill] max_kills must be a whole number"),
    ('[kill.gpu]\nmax_kills = -1\n', "[kill.gpu] max_kills must be a whole number"),
    ('[kill]\nnever = "alice"\n', "[kill] never must be a table"),
    ('[kill]\nonly = ["gpu"]\n', "[kill] only must be a table"),
    ('[kill.gpu]\nnever = "alice"\n', "a per-partition never table is not supported"),
])
def test_a_mistyped_kill_value_is_refused_and_named(tmp_path, monkeypatch, text, said):
    _config(tmp_path, monkeypatch, text)
    with pytest.raises(settings.ConfigError) as raised:
        kill_jobs.kill_gate("gpu")
    assert said in str(raised.value)


@pytest.mark.parametrize("value,users", [
    ("[]", []),
    ('["alice"]', ["alice"]),
    ('[" alice "]', ["alice"]),
    ('["alice", "bob"]', ["alice", "bob"]),
])
def test_a_list_of_names_is_read_as_written(tmp_path, monkeypatch, value, users):
    _config(tmp_path, monkeypatch, '[kill.only]\npartitions = ["gpu"]\n'
                                   '[kill.never]\nusers = %s\n' % value)
    gate = kill_jobs.kill_gate("gpu")
    assert gate.never.users == users
    assert bool(gate.blocks(partition="gpu", user="alice")) is bool(users)


def test_a_cap_of_zero_is_a_valid_cap(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, "[kill]\nmax_kills = 0\n")
    assert kill_jobs.kill_settings().max_kills == 0


def test_the_operator_lists_are_checked_the_same_way(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[operator]\nusers = "alice"\n')
    with pytest.raises(settings.ConfigError) as raised:
        operator_gate.allowlisted("al")
    assert "[operator] users must be a list" in str(raised.value)
    _config(tmp_path, monkeypatch, '[operator]\nusers = ["alice"]\n')
    assert operator_gate.allowlisted("al") == ""
    assert operator_gate.allowlisted("alice") == "[operator] users"


def test_the_two_stages_are_independent(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[kill.only]\nusers = ["a", "b"]\n[kill.never]\nusers = ["a"]\n'
                                   '[mail.never]\nusers = ["b"]\n')
    assert kill_jobs.kill_gate().blocks(user="a") and not kill_jobs.kill_gate().blocks(user="b")
    assert email_user.mail_gate().blocks(user="b") and not email_user.mail_gate().blocks(user="a")


def test_the_report_shows_the_only_and_never_lists(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch, '[kill.never]\nusers = ["svc"]\n[kill.rtx]\nmax_kills = 3\n')
    assert config_cmd.main([]) == 0
    printed = capsys.readouterr().out
    assert "users=svc" in printed
    assert printed.count("[kill.never]") == 0, "a nested field is not a partition override"
    assert "[kill.rtx]" in printed, "a real partition override still shows"


def test_a_mistyped_mail_key_is_an_error_and_names_the_real_ones(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[mail]\noauth_credential = "x.toml"\n')
    with pytest.raises(settings.ConfigError) as raised:
        email_user.mail_settings()
    assert "oauth_credentials" in str(raised.value)


def test_the_client_secret_is_never_printed(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch, "")
    monkeypatch.setenv(oauth_mail.SECRET_ENV, "the-actual-secret")
    monkeypatch.setenv(oauth_mail.CLIENT_ENV, "client-1")
    assert config_cmd.show() == 0
    printed = capsys.readouterr().out
    assert "the-actual-secret" not in printed
    assert "SGPU_SWEEP_O365_CLIENT_SECRET=***" in printed
    assert "client-1" in printed


def test_the_config_report_names_the_transport_and_the_credentials_path(tmp_path,
                                                                       monkeypatch, capsys):
    _config(tmp_path, monkeypatch, '[mail]\noauth_credentials = "secret.toml"\n')
    assert config_cmd.show() == 0
    printed = capsys.readouterr().out
    assert "transport" in printed and "oauth" in printed
    assert "secret.toml" in printed


def test_the_layout_is_derived_from_one_directory(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch,
            '[paths]\nbase = "%s"\n[sweep]\npartitions = ["a", "b"]\n' % tmp_path)
    layout = settings.layout()
    assert layout.base == str(tmp_path)
    assert layout.db == str(tmp_path / "idle.sqlite3")
    assert layout.actions == str(tmp_path / "actions")
    assert layout.notices == str(tmp_path / "notices")
    assert settings.partitions() == ("a", "b")
    assert settings.partitions(["b"]) == ("b",)


@pytest.mark.parametrize("value,said", [
    ('"gpu"', "[sweep] partitions must be a list, such as partitions = [\"name\"], not 'gpu'"),
    ('["gpu", ""]', "[sweep] an empty name in partitions matches nothing"),
    ('["gpu", 1]', "[sweep] partitions must list each entry as a quoted string, not 1"),
])
def test_configured_partitions_must_be_a_list_of_names(tmp_path, monkeypatch, value, said):
    _config(tmp_path, monkeypatch, "[sweep]\npartitions = %s\n" % value)
    for named in ((), ["other"]):
        with pytest.raises(settings.ConfigError) as caught:
            settings.partitions(named)
        assert str(caught.value).startswith(said), caught.value


@pytest.mark.parametrize("argv", [
    ["run", "--sweep"], ["run", "--sweep", "gpu", "--no-write"],
    ["sweep"], ["sweep", "--partition", "gpu"], ["config"],
])
def test_a_partition_string_is_refused_before_anything_is_measured(tmp_path, monkeypatch,
                                                                   capsys, argv):
    from sgpu.sweep import preflight

    def forbidden(*args, **kwargs):
        raise AssertionError("a refused configuration reached %r" % (args,))

    _config(tmp_path, monkeypatch, '[sweep]\npartitions = "gpu"\n')
    monkeypatch.setattr(preflight, "check", forbidden)
    monkeypatch.setattr(preflight, "resolve", forbidden)
    assert cli.invoke(argv) == 2
    assert "[sweep] partitions must be a list" in capsys.readouterr().err


def test_the_store_can_live_apart_from_the_output(tmp_path, monkeypatch):
    elsewhere = tmp_path / "lustre" / "jobsweep_data" / "idle.sqlite3"
    _config(tmp_path, monkeypatch,
            '[paths]\nbase = "%s"\ndb = "%s"\n' % (tmp_path / "out", elsewhere))
    layout = settings.layout()
    assert layout.db == str(elsewhere)
    assert layout.base == str(tmp_path / "out")
    assert layout.actions == str(tmp_path / "out" / "actions")
    assert layout.notices == str(tmp_path / "out" / "notices")
    assert layout.observations("gpu") == str(tmp_path / "out" / "idle_gpu.jsonl")


def test_a_relative_store_is_resolved_against_the_output(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch,
            '[paths]\nbase = "%s"\ndb = "store/idle.sqlite3"\n' % (tmp_path / "out"))
    assert settings.layout().db == str(tmp_path / "out" / "store" / "idle.sqlite3")


def test_the_store_falls_back_to_the_output_directory(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[paths]\nbase = "%s"\n' % (tmp_path / "out"))
    assert settings.layout().db == str(tmp_path / "out" / "idle.sqlite3")
    assert settings.Layout(str(tmp_path / "out")).db == str(tmp_path / "out" / "idle.sqlite3")


def test_the_store_follows_the_usual_precedence(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch,
            '[paths]\nbase = "%s"\ndb = "/from/file.sqlite3"\n' % (tmp_path / "out"))
    assert settings.layout().db == "/from/file.sqlite3"
    monkeypatch.setenv("SGPU_SWEEP_DB", "/from/env.sqlite3")
    assert settings.layout().db == "/from/env.sqlite3"
    assert settings.layout(db="/from/flag.sqlite3").db == "/from/flag.sqlite3"


def test_moving_the_store_changes_the_locking_decision(tmp_path, monkeypatch):
    monkeypatch.delenv("SGPU_SWEEP_NOLOCK", raising=False)
    monkeypatch.setenv("SGPU_NOLOCK_PATHS", "/scratch")
    _config(tmp_path, monkeypatch,
            '[paths]\nbase = "/scratch/somewhere/out"\n')
    assert settings.needs_nolock(settings.layout().db) is True
    _config(tmp_path, monkeypatch,
            '[paths]\nbase = "/scratch/somewhere/out"\n'
            'db = "%s"\n' % (tmp_path / "idle.sqlite3"))
    assert settings.needs_nolock(settings.layout().db) is False


def test_an_unknown_config_subcommand_is_refused(capsys):
    assert config_cmd.main(["shelvars"]) == 2
    assert "usage:" in capsys.readouterr().err


def test_an_unknown_path_key_is_refused(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[paths]\nlogs = "somewhere"\n')
    with pytest.raises(settings.ConfigError) as caught:
        settings.section(settings.config(), "paths", settings.PathSettings)
    assert "base" in str(caught.value) and "db" in str(caught.value)


@pytest.mark.parametrize("text,said", [
    ('base = "/srv/sgpu/rounds"\ndb = false', "[paths] db must be a string, not False"),
    ('base = "/srv/sgpu/rounds"\ndb = 0', "[paths] db must be a string, not 0"),
    ("base = false", "[paths] base must be a string, not False"),
    ('base = ["/srv"]', "[paths] base must be a string, not ['/srv']"),
    ("db_replicas = false", '[paths] db_replicas must be a path or a list of paths, such as '
                            'db_replicas = ["/path"], not False'),
    ("db_replicas = 0", "[paths] db_replicas must be a path or a list of paths"),
    ('db_replicas = ["/a.sqlite3", 3]',
     "[paths] db_replicas must list each path as a quoted string, not 3"),
    ('db_replicas = ["/a.sqlite3", false]',
     "[paths] db_replicas must list each path as a quoted string, not False"),
    ('db_replicas = ["/a.sqlite3", " "]',
     "[paths] an empty path in db_replicas names no file; remove it"),
])
@pytest.mark.parametrize("argv", [["config", "path", "store"], ["config", "path", "replicas"],
                                  ["config", "path", "output"], ["config"], ["config", "show"]])
def test_sweep_config_refuses_a_mistyped_path(tmp_path, monkeypatch, capsys, text, said, argv):
    _config(tmp_path, monkeypatch, "[paths]\n%s\n" % text)
    assert cli.main(argv) == 2
    printed = capsys.readouterr()
    assert printed.out == ""
    assert "sweep: " + said in printed.err


@pytest.mark.parametrize("text,store,replicas", [
    ('db = ""', "/srv/r/idle.sqlite3", ""),
    ('db = "s.sqlite3"', "/srv/r/s.sqlite3", ""),
    ('db_replicas = ""', "/srv/r/idle.sqlite3", ""),
    ("db_replicas = []", "/srv/r/idle.sqlite3", ""),
    ('db_replicas = "/m/a.sqlite3"', "/srv/r/idle.sqlite3", "/m/a.sqlite3"),
    ('db_replicas = ["/m/a.sqlite3", "/n/b.sqlite3"]', "/srv/r/idle.sqlite3",
     "/m/a.sqlite3:/n/b.sqlite3"),
])
def test_sweep_config_path_reads_each_documented_form(tmp_path, monkeypatch, capsys, text, store,
                                                     replicas):
    _config(tmp_path, monkeypatch, '[paths]\nbase = "/srv/r"\n%s\n' % text)
    assert cli.main(["config", "path", "store"]) == 0
    assert capsys.readouterr().out == store + "\n"
    assert cli.main(["config", "path", "replicas"]) == 0
    assert capsys.readouterr().out == replicas + "\n"


def test_an_empty_base_is_the_documented_default(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch, '[paths]\nbase = ""\n')
    assert cli.main(["config", "path", "store"]) == 0
    assert capsys.readouterr().out == os.path.join(os.getcwd(), "out", "idle.sqlite3") + "\n"


@pytest.mark.parametrize("text,said", [
    ("[query]\ntimezone = false\n", "[query] timezone must be a string, not False"),
    ("[mail]\ndomain = false\n", "[mail] domain must be a string, not False"),
    ("[mail]\nsince = 0\n", "[mail] since must be a string, not 0"),
    ("[mail]\nnotify = false\n", "[mail] notify must be a string, not False"),
    ('[mail]\nrecipients_file = ["who.toml"]\n',
     "[mail] recipients_file must be a string, not ['who.toml']"),
    ("[mail]\ntest_email = true\n", "[mail] test_email must be a string, not True"),
    ("[mail]\ntransport = 1\n", "[mail] transport must be a string, not 1"),
])
@pytest.mark.parametrize("argv", [["config"], ["config", "show"]])
def test_sweep_config_refuses_a_mistyped_mail_or_query_value(tmp_path, monkeypatch, capsys, text,
                                                             said, argv):
    _config(tmp_path, monkeypatch, text)
    assert cli.main(argv) == 2
    printed = capsys.readouterr()
    assert "sweep: " + said in printed.err
    assert text.split("\n")[0] + "\n" not in printed.out


@pytest.mark.parametrize("text,said", [
    ("[kill]\nrun = false\n", "[kill] run must be a string, not False"),
    ("[kill]\nrun = 0\n", "[kill] run must be a string, not 0"),
    ('[kill]\nrun = ["latest"]\n', "[kill] run must be a string, not ['latest']"),
    ("[kill.gpu]\nrun = false\n", "[kill.gpu] run must be a string, not False"),
])
@pytest.mark.parametrize("argv", [["config"], ["config", "show"]])
def test_sweep_config_refuses_a_kill_run_that_is_not_a_string(tmp_path, monkeypatch, capsys, text,
                                                              said, argv):
    _config(tmp_path, monkeypatch, text)
    assert cli.main(argv) == 2
    printed = capsys.readouterr()
    assert "sweep: " + said in printed.err
    assert "[kill]\n" not in printed.out


def test_a_kill_run_string_is_still_read(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[kill]\nrun = "latest"\n[kill.gpu]\nrun = ""\n')
    assert kill_jobs.kill_settings().run == "latest"
    assert kill_jobs.kill_settings("gpu").run == ""


@pytest.mark.parametrize("argv,text", [
    (["config", "defaults"], ""),
    (["config"], ""),
    (["config", "show"], '[mail]\ndomain = "x.edu"\n'),
])
def test_the_printed_configuration_shows_the_documented_notify_default(tmp_path, monkeypatch,
                                                                       capsys, argv, text):
    _config(tmp_path, monkeypatch, text)
    assert cli.main(argv) == 0
    lines = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert ["notify", "decided"] in lines


@pytest.mark.parametrize("text", ["", '[mail]\nnotify = ""\n'])
def test_an_unset_or_empty_notify_still_notices_decisions(tmp_path, monkeypatch, text):
    from sgpu.sweep import pipeline
    _config(tmp_path, monkeypatch, text)
    assert pipeline._notify(cli.RunArgs(), email_user.mail_settings()) == ("decided",)


def test_an_empty_mail_string_is_the_key_left_out(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[mail]\nfrom_address = ""\ntransport = ""\nsince = ""\n')
    assert email_user.sender() == email_user.DEFAULT_FROM
    assert email_user.transport() == "oauth"


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "-5", "2.5"])
def test_a_load_timeout_that_is_not_a_whole_number_of_seconds_is_refused(tmp_path, monkeypatch,
                                                                         value):
    _config(tmp_path, monkeypatch, "[store]\nload_timeout = %s\n" % value)
    with pytest.raises(settings.ConfigError,
                       match=r"\[store\] load_timeout must be a whole number of seconds"):
        settings.section(settings.config(), "store", settings.StoreSettings)


@pytest.mark.parametrize("value", ['"0880"', '"0o640"', '"1640"', '""', '" 0640"', "640"])
def test_a_store_mode_that_is_not_an_octal_permission_mode_is_refused(tmp_path, monkeypatch,
                                                                      value):
    _config(tmp_path, monkeypatch, "[store]\nmode = %s\n" % value)
    with pytest.raises(settings.ConfigError,
                       match=r'\[store\] mode must be an octal file mode from "0000" to "0777"'):
        settings.store_mode()


@pytest.mark.parametrize("value", ["0640", "600", "0777"])
def test_an_octal_store_mode_is_read(tmp_path, monkeypatch, value):
    _config(tmp_path, monkeypatch, '[store]\nmode = "%s"\n' % value)
    assert settings.store_mode() == value


@pytest.mark.parametrize("flag, variable", [(-5, ""), (None, "-5")])
def test_a_negative_load_timeout_from_the_flag_or_the_environment_is_refused(monkeypatch, flag,
                                                                            variable):
    from sgpu.sweep import pipeline
    monkeypatch.setenv("SGPU_SWEEP_LOAD_TIMEOUT", variable)
    with pytest.raises(settings.ConfigError, match=r"\$SGPU_SWEEP_LOAD_TIMEOUT must be a whole"):
        pipeline._load_timeout(cli.RunArgs(load_timeout=flag), settings.StoreSettings())
    assert pipeline._load_timeout(cli.RunArgs(load_timeout=0), settings.StoreSettings()) == 0


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "-5"])
def test_a_query_timeout_that_is_negative_or_not_finite_is_not_used(monkeypatch, value):
    from sgpu.sweep import query
    monkeypatch.setenv(query.TIMEOUT_ENV, value)
    assert query._timeout() == query.QUERY_TIMEOUT


def test_the_report_names_every_setting_and_marks_the_ones_from_the_file(tmp_path,
                                                                        monkeypatch, capsys):
    _config(tmp_path, monkeypatch,
            '[paths]\nbase = "%s"\n[kill]\nmax_kills = 7\n' % (tmp_path / "out"))
    assert config_cmd.main([]) == 0
    printed = capsys.readouterr().out

    for section, cls in config_cmd.SECTIONS:
        assert "[%s]" % section in printed, section
        for field in __import__("dataclasses").fields(cls):
            assert field.name in printed, "%s.%s missing" % (section, field.name)
    assert re.search(r"\* max_kills\s+7", printed)
    assert re.search(r"^\s+load_timeout\s+%d" % settings.StoreSettings.load_timeout,
                     printed, re.M)
    assert str(tmp_path / "out" / "idle.sqlite3") in printed


def test_the_report_shows_per_partition_overrides(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch,
            '[health]\nmax_confirmed_share = 0.5\n'
            '[health.kempner_rtx]\nmax_confirmed_share = 0.95\n')
    assert config_cmd.main([]) == 0
    assert "[health.kempner_rtx]  max_confirmed_share=0.95" in capsys.readouterr().out


SENTINEL = "sgpu-sentinel-0451"


@pytest.mark.parametrize("url", [
    "https://ops:%s@status.example.org" % SENTINEL,
    "https://ops:part/%s@status.example.org" % SENTINEL,
    "ops:%s@status.example.org" % SENTINEL,
])
def test_a_status_url_that_carries_a_credential_is_refused_unprinted(tmp_path, monkeypatch,
                                                                     capsys, url):
    _config(tmp_path, monkeypatch, '[health.status]\nurl = "%s"\n'
            '[[health.status.components]]\nname = "Scheduler"\n' % url)
    assert cli.main(["config"]) == 2
    out = capsys.readouterr()
    assert SENTINEL not in out.out + out.err
    assert "[health.status] url must not carry a credential" in out.err


def test_a_url_in_a_partition_table_is_printed_with_its_credential_masked(tmp_path, monkeypatch,
                                                                         capsys):
    _config(tmp_path, monkeypatch,
            '[health.gpu]\nstorage_script = "https://ops:part/%s@files.example.org/check"\n'
            % SENTINEL)
    assert config_cmd.main([]) == 0
    out = capsys.readouterr().out
    assert SENTINEL not in out
    assert "[health.gpu]  storage_script=https://***@files.example.org/check" in out


def test_a_nested_status_url_a_sweep_refuses_is_refused_without_its_credential(tmp_path,
                                                                              monkeypatch,
                                                                              capsys):
    _config(tmp_path, monkeypatch,
            '[health.gpu.status]\nurl = "https://ops:part/%s@status.example.org"\n' % SENTINEL)
    assert cli.main(["config"]) == 2
    printed = capsys.readouterr()
    assert SENTINEL not in printed.out + printed.err
    assert "sweep: [health.gpu] status: a per-partition status table is not supported" in (
        printed.err)


def test_a_value_is_printed_with_the_credential_of_its_url_masked():
    paths = settings.PathSettings(base="https://ops:part/%s@files.example.org" % SENTINEL,
                                  db_replicas=("ops:%s@mirror.example.org" % SENTINEL,))
    shown = config_cmd._value(paths)
    assert SENTINEL not in shown
    assert shown == "base=https://***@files.example.org, db_replicas=***@mirror.example.org"


def test_defaults_describes_no_file_at_all(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch,
            '[sweep]\npartitions = ["kempner_h100", "kempner_rtx"]\n'
            '[kill]\nmax_kills = 7\n')
    assert config_cmd.main(["defaults"]) == 0
    printed = capsys.readouterr().out
    assert "<none: built-in defaults>" in printed
    assert "kempner_h100" not in printed
    assert "partitions   <none>" in printed
    assert re.search(r"\n    max_kills +20\n", printed)
    marked = [line for line in printed.splitlines() if line.startswith("  *")]
    assert not marked, "these read as file-provided: %s" % marked


def test_the_report_says_which_environment_variables_are_in_force(tmp_path, monkeypatch,
                                                                 capsys):
    _config(tmp_path, monkeypatch, '[kill]\nmax_kills = 7\n')
    monkeypatch.setenv("SGPU_SWEEP_MAX_KILLS", "2")
    monkeypatch.setenv("SGPU_SWEEP_KILL", "1")
    assert config_cmd.main([]) == 0
    printed = capsys.readouterr().out
    assert "environment, which beats the file:" in printed
    assert "SGPU_SWEEP_MAX_KILLS=2" in printed and "[kill] max_kills" in printed
    assert "SGPU_SWEEP_KILL" not in printed, "no variable arms a stage, so none is reported"


def test_the_report_is_quiet_about_variables_nobody_set(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch, '[kill]\nmax_kills = 7\n')
    assert config_cmd.main([]) == 0
    assert "environment, which beats the file" not in capsys.readouterr().out


def test_the_bare_command_reports_rather_than_printing_usage(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch, '[kill]\nmax_kills = 7\n')
    assert config_cmd.main([]) == 0
    assert config_cmd.main(["show"]) == 0
    assert "[kill]" in capsys.readouterr().out


def test_the_report_takes_from_sgpu_scope_only_its_config_and_errors():
    """sweep, which loads the measuring side of sgpu scope, is imported only to render [sweep]."""
    assert "sgpu.sweep.sweep" not in imported_modules(config_cmd.__file__, "sgpu.sweep",
                                                      top_level=True)
    reached = scope_modules(imported_modules(config_cmd.__file__, "sgpu.sweep"),
                            LIGHT_SCOPE + ("sgpu.scope.config",))
    assert not reached, reached


def test_every_named_path_answers_with_one_line_a_shell_can_capture(tmp_path, monkeypatch,
                                                                   capsys):
    _config(tmp_path, monkeypatch, '[paths]\nbase = "%s"\n' % tmp_path)
    for name in config_cmd.PATHS:
        assert config_cmd.main(["path", name]) == 0, name
        lines = capsys.readouterr().out.splitlines()
        assert len(lines) == 1, (name, lines)
        if name == "replicas":
            assert all(p.startswith("/") for p in lines[0].split(settings.REPLICA_SEP) if p)
            continue
        assert lines[0].startswith("/"), (name, lines)
    assert config_cmd.main(["path", "logz"]) == 2
    assert config_cmd.main(["path"]) == 2
    assert capsys.readouterr().out == ""


def test_a_config_nobody_can_find_says_so_and_where_it_looked(tmp_path, monkeypatch,
                                                              capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SGPU_SWEEP_CONFIG", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    settings._CONFIG_CACHE.clear()

    assert config_cmd.show() == 0
    printed = capsys.readouterr().out
    assert "none found" in printed
    assert "looked in:" in printed
    for candidate in settings.config_search_paths():
        assert candidate in printed, candidate
    assert settings.CONFIG_ENV in printed


def test_a_config_it_finds_is_named(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SGPU_SWEEP_CONFIG", raising=False)
    (tmp_path / "sweep.toml").write_text('[sweep]\npartitions = ["gpu"]\n')
    settings._CONFIG_CACHE.clear()

    assert config_cmd.show() == 0
    printed = capsys.readouterr().out
    assert "sweep.toml" in printed and "none found" not in printed


_REAL_REPO_ROOT = settings.repo_root


def test_the_checkout_is_a_search_tier_so_a_clone_is_found_from_anywhere():
    root = _REAL_REPO_ROOT()
    if root is None:
        pytest.skip("sgpu is imported from an installed copy, not from a checkout")
    assert os.path.join(root, "src", "sgpu", "sweep", "settings.py") == \
        os.path.abspath(settings.__file__)


def test_the_working_directory_still_comes_first():
    assert settings.config_search_paths()[0] == "sweep.toml"


def test_the_per_user_path_stays_last():
    assert settings.config_search_paths()[-1].endswith(
        os.path.join("sgpu", "sweep.toml"))


def test_the_root_is_anchored_by_layout_and_not_found_by_walking_up(monkeypatch, tmp_path):
    fake = tmp_path / "not-a-checkout" / "settings.py"
    fake.parent.mkdir(parents=True)
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(settings, "__file__", str(fake))
    assert _REAL_REPO_ROOT() is None


def test_an_installed_wheel_gets_no_repo_tier(monkeypatch, tmp_path):
    wheel = tmp_path / "venv" / "lib" / "python3" / "site-packages" / "sgpu" / "sweep"
    wheel.mkdir(parents=True)
    monkeypatch.setattr(settings, "__file__", str(wheel / "settings.py"))
    assert _REAL_REPO_ROOT() is None


def test_the_marker_is_required_on_top_of_the_layout(monkeypatch, tmp_path):
    copied = tmp_path / "copy" / "src" / "sgpu" / "sweep"
    copied.mkdir(parents=True)
    monkeypatch.setattr(settings, "__file__", str(copied / "settings.py"))
    assert _REAL_REPO_ROOT() is None
    (tmp_path / "copy" / "pyproject.toml").write_text("")
    assert _REAL_REPO_ROOT() == str(tmp_path / "copy")


def test_the_timezone_setting_is_read_from_the_query_section():
    from sgpu.sweep import settings
    zone = settings.query_zone({"query": {"timezone": "Asia/Tokyo"}})
    assert zone is not None
    assert settings.records.in_zone("2026-08-22T14:00:47Z", zone).endswith("JST")


def test_the_flag_beats_the_configured_zone():
    from sgpu.sweep import settings
    zone = settings.query_zone({"query": {"timezone": "Asia/Tokyo"}}, flag="UTC")
    assert settings.records.in_zone("2026-08-22T14:00:47Z", zone).endswith("UTC")


def test_unset_means_this_machines_own_zone():
    from sgpu.sweep import settings
    assert settings.query_zone({}) is None


@pytest.mark.parametrize("where,expected", [
    ({"query": {"timezone": "Nowhere/Nothing"}}, "[query] timezone"),
    ({}, "--timezone"),
])
def test_a_zone_no_database_knows_is_refused_and_says_where_it_came_from(where, expected):
    from sgpu.sweep import settings
    flag = "" if where else "Nowhere/Nothing"
    with pytest.raises(settings.ConfigError) as exc:
        settings.query_zone(where, flag=flag)
    assert expected in str(exc.value)
    assert "America/New_York" in str(exc.value)


def test_an_unknown_key_in_the_query_section_is_refused():
    from sgpu.sweep import settings
    with pytest.raises(settings.ConfigError):
        settings.section({"query": {"timezon": "UTC"}}, "query", settings.QuerySettings)


def test_the_report_says_the_window_raises_the_runtime_floor(capsys):
    from sgpu.sweep import config_cmd
    assert config_cmd.show(table={"sweep": {"partitions": ["gpu"], "window": "180m",
                                            "min_elapsed": "30m"}}) == 0
    printed = capsys.readouterr().out
    assert "min_elapsed" in printed
    assert "180m" in printed.split("min_elapsed", 1)[1].splitlines()[0]


def test_a_floor_above_the_window_is_reported_as_itself(capsys):
    from sgpu.sweep import config_cmd
    assert config_cmd.show(table={"sweep": {"partitions": ["gpu"], "window": "180m",
                                            "min_elapsed": "4h"}}) == 0
    line = capsys.readouterr().out.split("min_elapsed", 1)[1].splitlines()[0]
    assert "4h" in line and "180m" not in line


def test_the_query_section_appears_in_the_config_report(capsys):
    from sgpu.sweep import config_cmd
    assert config_cmd.show(table={}) == 0
    printed = capsys.readouterr().out
    assert "[query]" in printed and "timezone" in printed


def test_the_run_selector_is_read_from_each_stages_own_section(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch,
            '[kill]\nrun = "latest"\n[mail]\nrun = "2-5"\nnotify = "wasteful"\n')
    assert kill_jobs.kill_settings().run == "latest"
    assert email_user.mail_settings().run == "2-5"
    assert email_user.mail_settings().notify == "wasteful"


def test_a_selector_written_after_only_is_refused(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[kill.only]\npartitions = ["a"]\nrun = "latest"\n')
    with pytest.raises(settings.ConfigError) as raised:
        kill_jobs.kill_settings()
    said = str(raised.value)
    assert "[kill.only]" in said and "run" in said


def test_the_notify_word_is_checked_against_the_vocabulary(tmp_path, monkeypatch):
    from sgpu.sweep import pipeline
    from sgpu.sweep.vocabulary import NOTIFY

    _config(tmp_path, monkeypatch, '[mail]\nnotify = "warn"\n')
    with pytest.raises(settings.ConfigError) as raised:
        pipeline._notify(cli.RunArgs(), email_user.mail_settings())
    said = str(raised.value)
    assert "warn" in said and all(word in said for word in NOTIFY)


def test_a_notify_environment_variable_beats_the_file_and_loses_to_the_flag(
        tmp_path, monkeypatch):
    from sgpu.sweep import pipeline

    _config(tmp_path, monkeypatch, '[mail]\nnotify = "decided"\n')
    monkeypatch.setenv("SGPU_SWEEP_NOTIFY", "wasteful")
    assert pipeline._notify(cli.RunArgs(), email_user.mail_settings()) == ("wasteful",)
    assert pipeline._notify(cli.RunArgs(notify="killed"), email_user.mail_settings()) == ("killed",)


def test_the_two_new_keys_appear_in_the_config_report(capsys):
    assert config_cmd.show(table={}) == 0
    printed = capsys.readouterr().out
    kill_block = printed.split("[kill]", 1)[1].split("[health]", 1)[0]
    mail_block = printed.split("[mail]", 1)[1].split("[operator]", 1)[0]
    assert "run" in kill_block
    assert "run" in mail_block and "notify" in mail_block


def test_the_report_does_not_leak_the_allowed_list_into_the_defaults(tmp_path, monkeypatch,
                                                                    capsys):
    _config(tmp_path, monkeypatch, '[kill.only]\npartitions = ["a-real-partition"]\n')
    assert config_cmd.show(table={}) == 0
    printed = capsys.readouterr().out
    assert "a-real-partition" not in printed, printed


def _health_file(tmp_path, text):
    path = tmp_path / "sweep-health-gate.toml"
    path.write_text(text)
    return path


def test_the_health_file_is_used_whole_instead_of_the_health_table(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch, '[health]\nmax_disrupted_share = 0.9\n')
    _health_file(tmp_path, '[health]\nmax_disrupted_share = 0.1\n')
    from sgpu.sweep import health_gate
    assert health_gate.bounds_for("gpu").max_disrupted_share == 0.1
    assert "is ignored" in capsys.readouterr().err


def test_without_a_health_file_the_health_table_of_sweep_toml_still_applies(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[health]\nmax_disrupted_share = 0.9\n')
    from sgpu.sweep import health_gate
    assert health_gate.bounds_for("gpu").max_disrupted_share == 0.9


def test_the_env_var_names_the_health_file(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, "")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    named = elsewhere / "gate.toml"
    named.write_text('[health]\nmax_silent_nodes_share = 0.33\n')
    monkeypatch.setenv(settings.HEALTH_CONFIG_ENV, str(named))
    from sgpu.sweep import health_gate
    assert health_gate.bounds_for("gpu").max_silent_nodes_share == 0.33


def test_a_named_health_file_that_is_missing_is_an_error(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, "")
    monkeypatch.setenv(settings.HEALTH_CONFIG_ENV, str(tmp_path / "nope.toml"))
    with pytest.raises(settings.ConfigError):
        settings.find_health_config()


def test_the_status_section_and_a_partition_override_load_from_the_health_file(
        tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, "")
    _health_file(tmp_path, '[health]\nmax_disrupted_share = 0.3\n'
                           '[health.rtx]\nmax_disrupted_share = 0.5\n'
                           '[health.status]\nrequired = true\n'
                           '[[health.status.components]]\nname = "Netscratch"\n')
    from sgpu.sweep import health_gate
    gpu, rtx = health_gate.bounds_for("gpu"), health_gate.bounds_for("rtx")
    assert gpu.max_disrupted_share == 0.3 and rtx.max_disrupted_share == 0.5
    assert gpu.status.required is True and gpu.status.components == [{"name": "Netscratch"}]


@pytest.mark.parametrize("value,shown", [("false", "False"), ("[]", "[]"), ('""', "''"),
                                         ("0", "0"), ('"strict"', "'strict'")])
def test_a_health_section_that_is_not_a_table_is_refused_not_defaulted(tmp_path, monkeypatch,
                                                                       value, shown):
    _config(tmp_path, monkeypatch, "health = %s\n" % value)
    from sgpu.sweep import health_gate
    with pytest.raises(settings.ConfigError) as raised:
        health_gate.bounds_for("gpu")
    assert str(raised.value) == "[health] must be a table, not %s" % shown


@pytest.mark.parametrize("value,shown", [("false", "False"), ("[]", "[]"), ('""', "''")])
def test_a_health_file_whose_section_is_not_a_table_does_not_drop_the_configured_gate(
        tmp_path, monkeypatch, capsys, value, shown):
    _config(tmp_path, monkeypatch, '[health]\nmax_disrupted_share = 0.05\n'
                                   'storage_paths = ["/scratch"]\n')
    _health_file(tmp_path, "health = %s\n" % value)
    from sgpu.sweep import health_gate
    with pytest.raises(settings.ConfigError) as raised:
        health_gate.bounds_for("gpu")
    assert str(raised.value) == "[health] must be a table, not %s" % shown
    capsys.readouterr()
    assert cli.main(["config"]) == 2
    printed = capsys.readouterr()
    assert "sweep: [health] must be a table, not %s" % shown in printed.err
    assert "[health]\n" not in printed.out


@pytest.mark.parametrize("name", ["sweep", "query", "paths", "store", "kill", "health", "mail",
                                  "operator"])
@pytest.mark.parametrize("value,shown", [("false", "False"), ("[]", "[]"), ('""', "''")])
def test_sweep_config_refuses_a_section_that_is_not_a_table(tmp_path, monkeypatch, capsys,
                                                            name, value, shown):
    _config(tmp_path, monkeypatch, "%s = %s\n" % (name, value))
    assert cli.main(["config"]) == 2
    printed = capsys.readouterr()
    assert "sweep: [%s] must be a table, not %s" % (name, shown) in printed.err
    assert "[%s]\n" % name not in printed.out


def test_a_mistyped_key_in_the_status_section_is_refused(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, "")
    _health_file(tmp_path, '[health.status]\nrequird = true\n')
    from sgpu.sweep import health_gate
    with pytest.raises(settings.ConfigError):
        health_gate.bounds_for("gpu")


@pytest.mark.parametrize("text, said", [
    ("[health]\nstorage_paths = {}\n", "[health] storage_paths must be a list, not a table"),
    ('[health]\nstorage_paths = {path = "/scratch"}\n',
     "[health] storage_paths must be a list, not a table"),
    ("[health]\nmax_disrupted_share = {}\n",
     "[health] max_disrupted_share must be a number, not a table"),
    ("[health]\nmin_history_runs = {}\n",
     "[health] min_history_runs must be a whole number, not a table"),
    ("[health]\nstorage_scan_procs = {}\n",
     "[health] storage_scan_procs must be true or false, not a table"),
    ('[health.rtx]\nstorage_script = {path = "x"}\n',
     "[health.rtx] storage_script must be a string, not a table"),
])
def test_a_table_for_a_health_field_is_refused_not_dropped(tmp_path, monkeypatch, text, said):
    _config(tmp_path, monkeypatch, "")
    _health_file(tmp_path, text)
    from sgpu.sweep import health_gate
    with pytest.raises(settings.ConfigError) as raised:
        health_gate.bounds_for("rtx")
    assert said in str(raised.value)


STORAGE_SCRIPT_IN = {
    "[health]": '[health]\nstorage_paths = ["/scratch"]\nstorage_script = %s\n',
    "[health.rtx]": '[health]\nstorage_paths = ["/scratch"]\n[health.rtx]\nstorage_script = %s\n',
}


@pytest.mark.parametrize("value,shown", [("false", "False"), ("true", "True"), ("0", "0"),
                                         ("1.5", "1.5"), ("[]", "[]"),
                                         ('["check.sh"]', "['check.sh']")])
@pytest.mark.parametrize("where", sorted(STORAGE_SCRIPT_IN))
def test_a_storage_script_that_is_not_a_string_is_refused_not_read_as_unset(
        tmp_path, monkeypatch, where, value, shown):
    _config(tmp_path, monkeypatch, "")
    _health_file(tmp_path, STORAGE_SCRIPT_IN[where] % value)
    from sgpu.sweep import health_gate
    with pytest.raises(settings.ConfigError) as raised:
        health_gate.bounds_for("rtx")
    assert str(raised.value) == "%s storage_script must be a string, not %s" % (where, shown)


def test_a_storage_script_of_the_wrong_type_in_one_partition_leaves_the_others_working(
        tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, "")
    _health_file(tmp_path, STORAGE_SCRIPT_IN["[health.rtx]"] % "false")
    from sgpu.sweep import health_gate
    assert health_gate.bounds_for("gpu").storage_script == ""
    with pytest.raises(settings.ConfigError, match=r"^\[health\.rtx\] storage_script must be"):
        health_gate.bounds_for("rtx")


def test_sweep_config_refuses_a_storage_script_that_is_not_a_string(tmp_path, monkeypatch,
                                                                     capsys):
    _config(tmp_path, monkeypatch, STORAGE_SCRIPT_IN["[health]"] % "false")
    assert cli.main(["config"]) == 2
    assert ("sweep: [health] storage_script must be a string, not False"
            in capsys.readouterr().err)


def test_an_empty_storage_script_is_unset(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, "")
    _health_file(tmp_path, STORAGE_SCRIPT_IN["[health.rtx]"] % '""')
    from sgpu.sweep import health_gate
    assert health_gate.bounds_for("rtx").storage_script == ""


class _Read(Exception):
    pass


def _readers(monkeypatch):
    """Every reader a sweep or a round calls before it measures, each recording its name and
    raising :class:`_Read`: preflight, squeue, Prometheus, sacct, the Slurm commands behind
    the node checks, the storage check and the status page."""
    from sgpu.scope import running, slurm
    from sgpu.sweep import disruption, preflight, status_page, storage_health, sweep
    called = []

    def reader(name):
        def read(*args, **kwargs):
            called.append(name)
            raise _Read(name)
        return read

    for owner, name in ((preflight, "check"), (preflight, "resolve"), (sweep, "identity_for"),
                        (sweep, "measure_timeseries"), (running, "fetch_jobs"),
                        (slurm, "fetch"), (disruption, "run_capture"),
                        (storage_health, "check_path"), (status_page, "fetch")):
        monkeypatch.setattr(owner, name, reader(name))
    return called


BAD_HEALTH_TABLES = [
    ('[health]\nstorage_paths = ["/scratch"]\nstorage_script = false\n',
     "[health] storage_script must be a string, not False"),
    ('[health]\nstorage_paths = ["/scratch"]\n[health.rtx]\nstorage_script = false\n',
     "[health.rtx] storage_script must be a string, not False"),
    ("[health.rtx]\nmax_disrupted_share = 1.5\n",
     "[health.rtx] max_disrupted_share must be a share from 0 to 1, not 1.5"),
    ("[health.rtx]\nmax_disruptd_share = 0.5\n", "[health.rtx] does not know max_disruptd_share"),
]

BAD_HEALTH_IDS = ["script", "other-partition-script", "other-partition-share",
                  "other-partition-key"]


@pytest.mark.parametrize("text,said", BAD_HEALTH_TABLES, ids=BAD_HEALTH_IDS)
def test_a_sweep_refuses_a_health_table_it_cannot_use_before_it_reads_anything(
        tmp_path, monkeypatch, capsys, text, said):
    _config(tmp_path, monkeypatch, text)
    called = _readers(monkeypatch)
    out = tmp_path / "out"
    assert cli.main(["sweep", "--partition", "gpu", "--out", str(out)]) == 2
    assert "sweep: " + said in capsys.readouterr().err
    assert called == [] and not out.exists()


@pytest.mark.parametrize("argv", [["--sweep", "gpu"], ["--sweep", "gpu", "--no-write"]],
                         ids=["round", "rehearsal"])
@pytest.mark.parametrize("text,said", BAD_HEALTH_TABLES, ids=BAD_HEALTH_IDS)
def test_a_round_refuses_a_health_table_it_cannot_use_before_it_reads_anything(
        tmp_path, monkeypatch, capsys, text, said, argv):
    from sgpu.sweep import pipeline
    _config(tmp_path, monkeypatch, text)
    called = _readers(monkeypatch)
    base = tmp_path / "base"
    monkeypatch.setenv("SGPU_SWEEP_BASE", str(base))
    assert pipeline.main(argv) == 2
    assert "sweep: " + said in capsys.readouterr().err
    assert called == [] and not base.exists()


def test_the_readers_are_seen_when_the_health_tables_are_sound(tmp_path, monkeypatch):
    from sgpu.sweep import pipeline
    _config(tmp_path, monkeypatch, "[health.rtx]\nmax_disrupted_share = 0.5\n")
    called = _readers(monkeypatch)
    monkeypatch.setenv("SGPU_SWEEP_BASE", str(tmp_path / "base"))
    with pytest.raises(_Read):
        cli.main(["sweep", "--partition", "gpu", "--out", str(tmp_path / "out")])
    assert pipeline.main(["--sweep", "gpu"]) == 1
    assert called == ["resolve", "check"]


@pytest.mark.parametrize("argv", [["config"], ["config", "show"]])
@pytest.mark.parametrize("text,said", BAD_HEALTH_TABLES, ids=BAD_HEALTH_IDS)
def test_sweep_config_refuses_a_health_table_a_sweep_would_refuse(tmp_path, monkeypatch, capsys,
                                                                  text, said, argv):
    _config(tmp_path, monkeypatch, text)
    assert cli.main(argv) == 2
    printed = capsys.readouterr()
    assert "sweep: " + said in printed.err
    assert "[health]\n" not in printed.out


def test_sweep_config_refuses_a_partition_table_of_the_health_file(tmp_path, monkeypatch,
                                                                   capsys):
    _config(tmp_path, monkeypatch, "")
    _health_file(tmp_path, "[health.rtx]\nstorage_script = false\n")
    assert cli.main(["config"]) == 2
    printed = capsys.readouterr()
    assert "sweep: [health.rtx] storage_script must be a string, not False" in printed.err
    assert "[health]\n" not in printed.out


def test_sweep_config_prints_a_sound_partition_table_of_the_health_section(tmp_path, monkeypatch,
                                                                           capsys):
    _config(tmp_path, monkeypatch, "[health.rtx]\nmax_disrupted_share = 0.5\n")
    assert cli.main(["config"]) == 0
    assert "  * [health.rtx]  max_disrupted_share=0.5\n" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [["config"], ["config", "show"]])
@pytest.mark.parametrize("text", [
    "[kill.gpu]\nmax_kills = {}\n",
    "[kill.gpu]\nmax_kills = -1\n",
    '[kill.gpu]\nmax_kills = "10"\n',
    "[kill.gpu]\nmax_kils = 10\n",
    '[kill.gpu]\nnever_kill = "alice"\n',
    '[kill.gpu.only]\npartitions = ["gpu"]\n',
], ids=["table", "negative", "text", "unknown-key", "text-list", "per-partition-only"])
def test_sweep_config_refuses_a_kill_partition_table_as_the_kill_stage_does(
        tmp_path, monkeypatch, capsys, text, argv):
    _config(tmp_path, monkeypatch, "[kill]\nmax_kills = 4\n" + text)
    with pytest.raises(settings.ConfigError) as raised:
        kill_jobs.kill_settings("gpu")
    assert str(raised.value).startswith("[kill.gpu] ")
    assert cli.main(argv) == 2
    printed = capsys.readouterr()
    assert "sweep: %s\n" % raised.value in printed.err
    assert "[kill]\n" not in printed.out


def test_sweep_config_prints_a_sound_kill_partition_table(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch, '[kill]\nmax_kills = 4\n[kill.gpu]\nmax_kills = 2\n')
    assert cli.main(["config"]) == 0
    assert "  * [kill.gpu]  max_kills=2\n" in capsys.readouterr().out


MAIL_TABLES = "Valid tables: [mail.never], [mail.only]"

KILL_KEYS = ("Valid keys: cpu_grace, gres_in_minor_order, labels, max_kills, never, never_kill, "
             "only, run")

KILL_EXEMPTION = '[kill.only]\npartitions = ["gpu"]\n[kill.neevr]\nusers = ["alice"]\n'

STRAY_TABLES = [
    ("mail", '[mail]\ndomain = "example.edu"\n[mail.onyl]\nusers = ["alice"]\n',
     "[mail] does not know the table [mail.onyl]. " + MAIL_TABLES),
    ("mail", '[mail.never]\nusers = ["bob"]\n[mail.nevr]\nusers = ["alice"]\n',
     "[mail] does not know the table [mail.nevr]. " + MAIL_TABLES),
    ("kill", KILL_EXEMPTION, "[kill.neevr] does not know users. " + KILL_KEYS),
    ("kill", '[kill.onyl]\npartitions = ["gpu"]\n',
     "[kill.onyl] does not know partitions. " + KILL_KEYS),
    ("paths", '[paths.extra]\ndb = "x.sqlite3"\n',
     "[paths] does not know the table [paths.extra]. [paths] has no tables"),
    ("store", "[store.lock]\nnolock = true\n",
     "[store] does not know the table [store.lock]. [store] has no tables"),
    ("query", '[query.zone]\ntimezone = "UTC"\n',
     "[query] does not know the table [query.zone]. [query] has no tables"),
    ("operator", '[operator.only]\nusers = ["alice"]\n',
     "[operator] does not know the table [operator.only]. [operator] has no tables"),
]

STRAY_IDS = ["mail-allowlist", "mail-exclusion", "kill-exemption", "kill-allowlist", "paths",
             "store", "query", "operator"]


@pytest.mark.parametrize("argv", [["config"], ["config", "show"]])
@pytest.mark.parametrize("name,text,said", STRAY_TABLES, ids=STRAY_IDS)
def test_sweep_config_refuses_a_table_no_stage_reads(tmp_path, monkeypatch, capsys, name, text,
                                                     said, argv):
    _config(tmp_path, monkeypatch, text)
    assert cli.main(argv) == 2
    printed = capsys.readouterr()
    assert "sweep: %s\n" % said in printed.err
    assert "[%s]\n" % name not in printed.out and "alice" not in printed.out


@pytest.mark.parametrize("argv", [["--sweep", "gpu"], ["--sweep", "gpu", "--no-write"],
                                  ["--kill"], ["--email"]],
                         ids=["round", "rehearsal", "kill", "email"])
@pytest.mark.parametrize("name,text,said", STRAY_TABLES[:6], ids=STRAY_IDS[:6])
def test_a_round_refuses_a_table_no_stage_reads_before_it_reads_anything(
        tmp_path, monkeypatch, capsys, name, text, said, argv):
    from sgpu.sweep import pipeline
    _config(tmp_path, monkeypatch, text)
    called = _readers(monkeypatch)
    base = tmp_path / "base"
    monkeypatch.setenv("SGPU_SWEEP_BASE", str(base))
    assert pipeline.main(argv) == 2
    assert "sweep: %s\n" % said in capsys.readouterr().err
    assert called == [] and not base.exists()


@pytest.mark.parametrize("name,cls", [
    ("paths", settings.PathSettings), ("store", settings.StoreSettings),
    ("query", settings.QuerySettings), ("mail", email_user.MailSettings),
    ("operator", operator_gate.OperatorSettings),
])
def test_a_section_read_whole_never_repeats_a_credential_in_a_table_name(name, cls):
    table = {name: {"https://alice:SENTINEL@prom.example.org": {"users": ["alice"]}}}
    with pytest.raises(settings.ConfigError) as raised:
        settings.section(table, name, cls)
    said = str(raised.value)
    assert said.startswith("[%s] does not know the table [%s.https://***@prom.example.org]"
                           % (name, name))
    assert "SENTINEL" not in said


def test_a_misspelled_mail_allowlist_refuses_the_mail_gate(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, STRAY_TABLES[0][1])
    with pytest.raises(settings.ConfigError, match=re.escape(STRAY_TABLES[0][2])):
        email_user.mail_gate()


def _kill_record(tmp_path, monkeypatch):
    monkeypatch.setenv("SGPU_SWEEP_BASE", str(tmp_path / "base"))
    record = {"run_id": "R1", "partition": "gpu", "jobid": "1", "user": "alice",
              "account": "lab", "qualified": True, "start_s": 1_790_000_000}
    artifact = tmp_path / "idle_gpu.jsonl.last"
    artifact.write_text(json.dumps(record) + "\n")
    return record, str(artifact)


def test_a_misspelled_kill_exemption_refuses_every_selection(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch, KILL_EXEMPTION)
    said = STRAY_TABLES[2][2]
    record, artifact = _kill_record(tmp_path, monkeypatch)
    out = tmp_path / "actions"
    selections = (lambda: kill_jobs.kill_gate("gpu"),
                  lambda: kill_jobs.decide([record]),
                  lambda: kill_jobs.decide_records([record], None, str(out),
                                                   store=str(tmp_path / "none.sqlite3")))
    for select in selections:
        with pytest.raises(settings.ConfigError) as raised:
            select()
        assert str(raised.value) == said
    assert cli.main(["kill-jobs", artifact, "--out", str(out)]) == 2
    assert "sweep: %s\n" % said in capsys.readouterr().err
    assert not out.exists()


def test_a_misspelled_kill_table_still_meets_the_cancellation_refusal_first(tmp_path,
                                                                           monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("a refused command reached %r" % (args,))

    monkeypatch.setattr(operator_gate, "admin_level", forbidden)
    monkeypatch.setattr(operator_gate, "require", forbidden)
    _config(tmp_path, monkeypatch, KILL_EXEMPTION)
    record, artifact = _kill_record(tmp_path, monkeypatch)
    out = tmp_path / "actions"
    assert cli.main(["run", "--kill", "execute"]) == 2
    assert cli.main(["kill-jobs", artifact, "--out", str(out), "--execute"]) == 2
    assert kill_jobs.decide_records([record], None, str(out), execute=True) == (2, None)
    with pytest.raises(kill_jobs.Disabled):
        kill_jobs.decide([record], execute=True)
    err = capsys.readouterr().err
    assert err.count("does not cancel jobs") == 3 and "does not know" not in err
    assert not out.exists()


def test_a_table_for_max_kills_is_refused_not_the_default_cap(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, "[kill]\nmax_kills = {}\n")
    with pytest.raises(settings.ConfigError) as raised:
        kill_jobs.kill_settings()
    assert "[kill] max_kills must be a whole number, not a table" in str(raised.value)


def test_a_table_inside_one_partition_override_leaves_the_others_working(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch,
            "[kill]\nmax_kills = 4\n[kill.rtx]\nmax_kills = 2\n[kill.gpu]\nmax_kills = {}\n")
    assert kill_jobs.kill_settings().max_kills == 4
    assert kill_jobs.kill_settings("rtx").max_kills == 2
    with pytest.raises(settings.ConfigError,
                       match=r"\[kill\.gpu\] max_kills must be a whole number, not a table"):
        kill_jobs.kill_settings("gpu")


def test_the_report_names_the_health_file(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch, "")
    named = _health_file(tmp_path, '[health]\nmax_disrupted_share = 0.1\n')
    assert config_cmd.show() == 0
    out = capsys.readouterr().out
    assert "health gate: %s" % named in out


def test_a_malformed_integer_override_is_a_config_error_naming_the_variable(monkeypatch):
    monkeypatch.setenv("SGPU_SWEEP_MAX_KILLS", "twenty")
    with pytest.raises(settings.ConfigError, match="SGPU_SWEEP_MAX_KILLS"):
        settings.pick(None, "SGPU_SWEEP_MAX_KILLS", 20, 20, coerce=settings.as_int)


def test_the_round_lock_admits_one_round_and_releases_after_it(tmp_path):
    with settings.round_lock(str(tmp_path)) as held:
        assert (tmp_path / settings.LOCK_NAME).exists() and held
        with pytest.raises(settings.Busy, match="another round holds"):
            with settings.round_lock(str(tmp_path)):
                pass
    assert not (tmp_path / settings.LOCK_NAME).exists()


def test_a_lock_service_that_does_not_answer_refuses_the_round_before_claiming(
        tmp_path, monkeypatch):
    from sgpu import _lockprobe

    monkeypatch.setenv("SGPU_SWEEP_NOLOCK", "0")
    monkeypatch.setenv("SGPU_LOCK_PROBE_SECONDS", "0.5")
    monkeypatch.setattr(_lockprobe, "CHILD_CODE", "import time\ntime.sleep(30)\n")
    monkeypatch.setattr(_lockprobe, "_PASSED", set())
    out = tmp_path / "out"
    db = tmp_path / "db"
    db.mkdir()
    store = db / "idle.sqlite3"
    with pytest.raises(settings.ConfigError, match="did not answer") as raised:
        with settings.round_lock(str(out), store=str(store)):
            pytest.fail("a round ran without an answer from the lock service")
    assert str(db) in str(raised.value)
    assert not (out / settings.LOCK_NAME).exists()
    assert not store.exists()


def test_the_probe_asks_the_directory_of_the_store_and_not_of_the_round_lock(
        tmp_path, monkeypatch):
    from sgpu import _lockprobe

    monkeypatch.setenv("SGPU_SWEEP_NOLOCK", "0")
    monkeypatch.delenv(_lockprobe.PROBE_ENV, raising=False)
    monkeypatch.setattr(_lockprobe, "_PASSED", set())
    out = tmp_path / "out"
    db = tmp_path / "db"
    db.mkdir()
    with settings.round_lock(str(out), store=str(db / "idle.sqlite3")):
        assert (db / ".sgpu-lockprobe").exists()
        assert not (out / ".sgpu-lockprobe").exists()


def test_a_round_that_names_no_store_starts_no_probe(tmp_path, monkeypatch):
    from sgpu import _lockprobe

    monkeypatch.setenv("SGPU_SWEEP_NOLOCK", "0")
    monkeypatch.setattr(_lockprobe, "_PASSED", set())
    monkeypatch.setattr(_lockprobe.subprocess, "Popen",
                        lambda *a, **k: pytest.fail("a round without a store started a probe"))
    with settings.round_lock(str(tmp_path)) as held:
        assert held and (tmp_path / settings.LOCK_NAME).exists()


def test_a_store_directory_that_does_not_exist_starts_no_probe(tmp_path, monkeypatch):
    from sgpu import _lockprobe

    monkeypatch.setenv("SGPU_SWEEP_NOLOCK", "0")
    monkeypatch.setattr(_lockprobe, "_PASSED", set())
    monkeypatch.setattr(_lockprobe.subprocess, "Popen",
                        lambda *a, **k: pytest.fail("a missing store directory started a probe"))
    with settings.round_lock(str(tmp_path), store=str(tmp_path / "missing" / "idle.sqlite3")) \
            as held:
        assert held and (tmp_path / settings.LOCK_NAME).exists()


def test_a_round_with_nolock_starts_no_probe(tmp_path, monkeypatch):
    from sgpu import _lockprobe

    monkeypatch.setenv("SGPU_SWEEP_NOLOCK", "1")
    monkeypatch.setattr(_lockprobe, "_PASSED", set())
    monkeypatch.setattr(_lockprobe.subprocess, "Popen",
                        lambda *a, **k: pytest.fail("a nolock round started a probe"))
    with settings.round_lock(str(tmp_path), store=str(tmp_path / "idle.sqlite3")) as held:
        assert held and (tmp_path / settings.LOCK_NAME).exists()
    assert list(tmp_path.iterdir()) == []


def test_an_inactive_round_starts_no_probe(tmp_path, monkeypatch):
    from sgpu import _lockprobe

    monkeypatch.setenv("SGPU_SWEEP_NOLOCK", "0")
    monkeypatch.setattr(_lockprobe, "_PASSED", set())
    monkeypatch.setattr(_lockprobe.subprocess, "Popen",
                        lambda *a, **k: pytest.fail("an inactive round started a probe"))
    with settings.round_lock(str(tmp_path), active=False,
                             store=str(tmp_path / "idle.sqlite3")) as held:
        assert held is None
    assert list(tmp_path.iterdir()) == []


def test_a_lock_left_by_a_dead_process_on_this_host_is_taken_over(tmp_path):
    import json
    import socket

    (tmp_path / settings.LOCK_NAME).write_text(json.dumps(
        {"host": socket.gethostname(), "pid": 2 ** 22 + 12345, "since": "earlier"}))
    with settings.round_lock(str(tmp_path)) as held:
        assert held


def test_a_lock_held_from_another_host_is_never_taken_over(tmp_path):
    import json

    (tmp_path / settings.LOCK_NAME).write_text(json.dumps(
        {"host": "elsewhere.example", "pid": 1, "since": "earlier"}))
    with pytest.raises(settings.Busy, match="elsewhere.example"):
        with settings.round_lock(str(tmp_path)):
            pass


def test_a_new_lock_directory_reaches_the_disk_before_the_lock_is_taken(tmp_path, fsyncs):
    with settings.round_lock(str(tmp_path / "site" / "base")):
        assert {fsyncs.of(tmp_path), fsyncs.of(tmp_path / "site")} <= set(fsyncs)


def test_a_lock_directory_that_cannot_reach_the_disk_refuses_the_round_and_is_taken_back(
        tmp_path, fsyncs):
    fsyncs.fail_directories = True
    with pytest.raises(settings.ConfigError, match="could not be made and forced to disk"):
        with settings.round_lock(str(tmp_path / "site" / "base")):
            pass
    assert list(tmp_path.iterdir()) == []


def test_an_inactive_lock_takes_nothing(tmp_path):
    with settings.round_lock(str(tmp_path), active=False) as held:
        assert held is None
    assert list(tmp_path.iterdir()) == []


def test_a_round_never_removes_a_lock_it_does_not_hold(tmp_path):
    import json

    lock = tmp_path / settings.LOCK_NAME
    with settings.round_lock(str(tmp_path)):
        lock.write_text(json.dumps({"host": "other", "pid": 1, "nonce": "theirs"}))
    assert lock.exists()


def test_a_takeover_already_under_way_refuses_the_round(tmp_path):
    import json
    import socket

    stale = {"host": socket.gethostname(), "pid": 2 ** 22 + 12345, "since": "earlier"}
    (tmp_path / settings.LOCK_NAME).write_text(json.dumps(stale))
    (tmp_path / (settings.LOCK_NAME + ".takeover")).write_text("")
    with pytest.raises(settings.Busy):
        with settings.round_lock(str(tmp_path)):
            pass


def test_sigterm_unwinds_a_round_and_releases_its_lock(tmp_path):
    import os
    import signal

    with pytest.raises(settings.Terminated):
        with settings.round_lock(str(tmp_path)):
            os.kill(os.getpid(), signal.SIGTERM)
    assert not (tmp_path / settings.LOCK_NAME).exists()
    assert signal.getsignal(signal.SIGTERM) is not settings._terminate


SECRET_URL = '"https://alice:SENTINEL@prom.example.org"'


@pytest.mark.parametrize("body", [
    "[sweep]\nout_dir = [%s]\n",
    "[sweep]\nwindow = %s\n",
    "[sweep]\npartitions = [{ at = %s }]\n",
    '[sweep]\n"alice:SENTINEL@prom.example.org" = 1\n',
    "[paths]\ndb = [%s]\n",
    "[paths]\ndb_replicas = [[%s]]\n",
    "[query]\ntimezone = [%s]\n",
    "[store]\nnolock = %s\n",
    "[store]\nmode = %s\n",
    "[mail]\nsendmail = [%s]\n",
    "[mail]\nfrom_address = { at = %s }\n",
    "[mail]\ntemplate_metrics = [[%s]]\n",
    '[mail]\n"alice:SENTINEL@prom.example.org" = 1\n',
    "[health]\nmaint_grace = %s\n",
    "[health]\nmin_coverage = %s\n",
    "[health.status]\nrefuse_on = %s\n",
    "[health.status]\nrefuse_on = [%s]\n",
    "[health.status]\nurl = [%s]\n",
    "[health.status]\nurl = { at = %s }\n",
    "[[health.status.components]]\nname = \"gpu\"\n\"alice:SENTINEL@prom.example.org\" = 1\n",
    "query = %s\n",
])
def test_a_refused_sweep_value_never_repeats_a_credential(tmp_path, monkeypatch, body):
    _config(tmp_path, monkeypatch, body.replace("%s", SECRET_URL))
    with pytest.raises(settings.ConfigError) as raised:
        config_cmd.show(out=io.StringIO())
    assert "SENTINEL" not in str(raised.value).upper()


@pytest.mark.parametrize("body", [
    '[kill."alice:SENTINEL@prom.example.org"]\nbogus = 1\n',
    '[kill."alice:SENTINEL@prom.example.org"]\nmax_kills = "x"\n',
    '[health."alice:SENTINEL@prom.example.org"]\nmin_coverage = "x"\n',
    '[health."alice:SENTINEL@prom.example.org".status]\nurl = ""\n',
])
def test_a_refused_partition_table_never_repeats_a_credential_in_its_name(tmp_path, monkeypatch,
                                                                          body):
    _config(tmp_path, monkeypatch, body)
    with pytest.raises(settings.ConfigError) as raised:
        config_cmd.show(out=io.StringIO())
    assert "SENTINEL" not in str(raised.value).upper()
    assert "***@prom.example.org" in str(raised.value)


def test_a_partition_table_is_printed_without_a_credential_in_its_name(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[kill."alice:SENTINEL@prom.example.org"]\nmax_kills = 1\n')
    out = io.StringIO()
    config_cmd.show(out=out)
    assert "SENTINEL" not in out.getvalue().upper()
    assert "[kill.***@prom.example.org]" in out.getvalue()


def test_an_unknown_kill_label_is_refused_without_its_credential(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch,
            '[kill]\nlabels = ["https://alice:SENTINEL@prom.example.org"]\n')
    with pytest.raises(settings.ConfigError) as raised:
        kill_jobs.kill_labels()
    assert "SENTINEL" not in str(raised.value).upper()
    assert "'https://***@prom.example.org' is not a verdict" in str(raised.value)


@pytest.mark.parametrize("value", [
    "{ gpu = false }", "{ gpu = { sm_act = 1 } }", "[{ gpu = false }]", "true", "[true]",
])
def test_template_metrics_written_as_anything_but_quoted_names_is_refused(tmp_path, monkeypatch,
                                                                         value):
    _config(tmp_path, monkeypatch, "[mail]\ntemplate_metrics = %s\n" % value)
    with pytest.raises(settings.ConfigError) as raised:
        email_user.mail_settings()
    assert "template_metrics must" in str(raised.value)


def test_a_since_that_is_not_an_age_is_refused_without_its_credential():
    from sgpu.sweep import query
    with pytest.raises(settings.ConfigError) as raised:
        query.since_instant("https://alice:SENTINEL@prom.example.org", "[mail] since")
    assert "SENTINEL" not in str(raised.value).upper()


def test_a_transport_sgpu_does_not_know_is_refused_without_its_credential(tmp_path,
                                                                          monkeypatch):
    _config(tmp_path, monkeypatch, "[mail]\ntransport = %s\n" % SECRET_URL)
    with pytest.raises(settings.ConfigError) as raised:
        email_user.transport()
    assert "SENTINEL" not in str(raised.value).upper()


def test_cpu_jobs_is_off_by_default():
    from sgpu.sweep import sweep
    assert sweep.settings_of({}).cpu_jobs is False


def test_cpu_idle_count_defaults_to_one():
    from sgpu.sweep import sweep
    assert sweep.settings_of({}).cpu_idle_count == 1


@pytest.mark.parametrize("value", [0, -1, 1.5, "2", True])
def test_a_cpu_idle_count_that_is_not_a_positive_whole_number_is_refused(value):
    from sgpu.sweep import sweep
    with pytest.raises(settings.ConfigError) as caught:
        sweep.settings_of({"sweep": {"cpu_idle_count": value}})
    assert str(caught.value) == (
        "[sweep] cpu_idle_count must be a whole number, 1 or more, not %r" % value)


@pytest.mark.parametrize("value", ["false", 1])
def test_cpu_jobs_refuses_a_value_that_is_not_a_boolean(value):
    from sgpu.sweep import sweep
    with pytest.raises(settings.ConfigError) as caught:
        sweep.settings_of({"sweep": {"cpu_jobs": value}})
    assert str(caught.value) == "[sweep] cpu_jobs must be true or false, not %r" % value


@pytest.mark.parametrize("given,jobs,count", [({}, False, 1),
                                            ({"cpu_jobs": True, "cpu_idle_count": 3}, True, 3)])
def test_the_plan_carries_both_cpu_settings(monkeypatch, given, jobs, count):
    from sgpu.sweep import sweep
    chosen = sweep.settings_of({"sweep": given})
    assert (chosen.cpu_jobs, chosen.cpu_idle_count) == (jobs, count)
    plan = _plan(monkeypatch, chosen)
    assert (plan.cpu_jobs, plan.cpu_idle_count) == (jobs, count)


def test_config_show_prints_the_cpu_fallbacks():
    out = io.StringIO()
    assert config_cmd.show(table={}, out=out) == 0
    lines = out.getvalue().splitlines()
    idle = lines.index('    idle_gpus     <unset>   -> "all"')
    assert lines[idle + 1:idle + 3] == [
        "    cpu_jobs      <unset>   -> false",
        "    cpu_idle_count  <unset>   -> 1",
    ]


@pytest.mark.parametrize("jobs,shown", [("true", "True"), ("false", "False")])
def test_config_show_marks_cpu_settings_even_when_cpu_jobs_is_false(
        tmp_path, monkeypatch, capsys, jobs, shown):
    _config(tmp_path, monkeypatch, "[sweep]\ncpu_jobs = %s\ncpu_idle_count = 2\n" % jobs)
    assert cli.main(["config"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "  * cpu_jobs      %s" % shown in lines
    assert "  * cpu_idle_count  2" in lines


def _class_cells(table: dict) -> list[list[str]]:
    out = io.StringIO()
    assert config_cmd.show(table=table, out=out) == 0
    lines = out.getvalue().splitlines()
    start = lines.index("classes:")
    end = lines.index("[query]")
    cells = [line.split(maxsplit=3) for line in lines[start + 1:end]]
    assert cells[0] == ["class", "kind", "warning", "cancel"]
    assert [row[:2] for row in cells[1:]] == [
        ["cpu-good", "cpu"], ["cpu-bad", "cpu"], ["cpu-wasteful", "cpu"],
        ["gpu-good", "gpu"], ["gpu-bad", "gpu"], ["gpu-wasteful", "gpu"],
        ["good", "gpu"], ["bad", "gpu"], ["wasteful", "gpu"],
    ]
    return cells[1:]


def _table_cells(table: dict) -> list[list[str]]:
    out = io.StringIO()
    config_cmd._class_table(table, out)
    lines = out.getvalue().splitlines()
    assert lines[0] == "classes:"
    return [line.split(maxsplit=3) for line in lines[2:]]


def test_the_default_class_table_only_cancels_wasteful():
    assert [row[2:] for row in _class_cells({})] == [
        ["no", "no"], ["no", "no"], ["no", "no"],
        ["no", "no"], ["no", "no"], ["no", "no"],
        ["no", "no"], ["no", "no"], ["no", "yes"],
    ]


def test_the_class_table_reads_all_three_warning_classes_from_the_list():
    table = {"mail": {"notify": ["cpu-wasteful", "gpu-wasteful", "wasteful"]}}
    assert [row[2:] for row in _table_cells(table)] == [
        ["no", "no"], ["no", "no"], ["yes", "no"],
        ["no", "no"], ["no", "no"], ["yes", "no"],
        ["no", "no"], ["no", "no"], ["yes", "yes"],
    ]


def test_the_class_table_cancels_only_the_two_gpu_wasteful_classes():
    table = {"kill": {"labels": ["gpu-wasteful", "wasteful"]}}
    assert [row[2:] for row in _class_cells(table)] == [
        ["no", "no"], ["no", "no"], ["no", "no"],
        ["no", "no"], ["no", "no"], ["no", "yes"],
        ["no", "no"], ["no", "no"], ["no", "yes"],
    ]


@pytest.mark.parametrize("notify", ["cpu-wasteful", "gpu-wasteful", "wasteful", "decided", "ful"])
def test_the_class_table_reads_a_single_notify_word_exactly(notify):
    rows = _class_cells({"mail": {"notify": notify}})
    assert [(row[0], row[2]) for row in rows] == [
        (row[0], "yes" if row[0] == notify else "no") for row in rows]


def test_the_class_table_names_partition_exceptions_in_sorted_order():
    table = {"kill": {"labels": ["wasteful", "gpu-wasteful"],
                      "zeta": {"labels": ["wasteful"]},
                      "alpha": {"labels": ["wasteful"]},
                      "same": {"labels": ["wasteful", "gpu-wasteful"]},
                      "inherited": {"max_kills": 1}}}
    rows = _class_cells(table)
    assert rows[5] == ["gpu-wasteful", "gpu", "no", "yes, not in alpha, zeta"]
    assert rows[8] == ["wasteful", "gpu", "no", "yes"]


def test_the_class_table_masks_partition_names():
    table = {"kill": {"labels": ["gpu-wasteful"],
                      "https://alice:SENTINEL@prom.example.org": {"labels": ["wasteful"]}}}
    rows = _class_cells(table)
    assert rows[5] == [
        "gpu-wasteful", "gpu", "no", "yes, not in https://***@prom.example.org"]
    assert "SENTINEL" not in str(rows)


def test_the_class_table_uses_the_default_for_empty_labels():
    rows = _class_cells({"kill": {"labels": [], "gpu": {"labels": []}}})
    assert [row[3] for row in rows] == ["no"] * 8 + ["yes"]


def test_good_and_bad_classes_never_warn_or_cancel_even_if_listed():
    classes = ["cpu-good", "cpu-bad", "gpu-good", "gpu-bad", "good", "bad"]
    rows = _table_cells({"mail": {"notify": classes}, "kill": {"labels": classes}})
    assert [row[2:] for row in rows] == [["no", "no"]] * 9


def test_the_class_table_does_not_load_the_live_config(monkeypatch):
    def unexpected_config() -> dict:
        pytest.fail("the built-in defaults must not load a config file")

    monkeypatch.setattr(settings, "config", unexpected_config)
    assert _class_cells({})[-1] == ["wasteful", "gpu", "no", "yes"]


def test_showing_cpu_wasteful_does_not_make_it_a_kill_label(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[kill]\nlabels = ["cpu-wasteful"]\n')
    assert _class_cells(settings.config())[2] == ["cpu-wasteful", "cpu", "no", "yes"]
    with pytest.raises(settings.ConfigError, match="cpu-wasteful"):
        kill_jobs.kill_labels()


def test_showing_cpu_wasteful_does_not_make_it_a_notify_word(tmp_path, monkeypatch):
    from sgpu.sweep import pipeline
    _config(tmp_path, monkeypatch, '[mail]\nnotify = "cpu-wasteful"\n')
    assert _class_cells(settings.config())[2] == ["cpu-wasteful", "cpu", "yes", "no"]
    with pytest.raises(settings.ConfigError, match="cpu-wasteful"):
        pipeline._notify(cli.RunArgs(), email_user.mail_settings())


def test_an_existing_config_report_changes_only_by_the_cpu_keys_and_class_table(monkeypatch):
    for name, _ in config_cmd.OVERRIDES:
        monkeypatch.delenv(name, raising=False)
    table = {"sweep": {"partitions": ["gpu"], "window": "3h", "min_elapsed": "4h",
                       "min_idle": "2h", "idle_gpus": "any", "workers": 2},
             "paths": {"base": "/configured/output"},
             "mail": {"notify": "gpu-wasteful"},
             "kill": {"labels": ["wasteful", "gpu-wasteful"]}}
    out = io.StringIO()
    assert config_cmd.show(table=table, out=out) == 0
    lines = out.getvalue().splitlines()
    start, end = lines.index("classes:"), lines.index("[query]")
    outside = [line for line in lines[:start] + lines[end:]
               if line.split()[:1] not in (["cpu_jobs"], ["cpu_idle_count"])]
    layout = settings.layout(table)
    before = [
        "config     : <none: built-in defaults>",
        "output     : %s" % layout.base,
        "store      : %s" % layout.db,
        "actions    : %s" % layout.actions,
        "notices    : %s" % layout.notices,
        "",
        "[sweep]",
        "  * partitions   gpu",
        "  * window        3h",
        "  * min_elapsed   4h",
        "  * min_idle      2h",
        "  * idle_gpus     any",
        "  * workers       2",
    ]
    sections = io.StringIO()
    for name, cls in config_cmd.SECTIONS:
        config_cmd._section(name, cls, table, sections)
    assert outside == before + sections.getvalue().splitlines()
