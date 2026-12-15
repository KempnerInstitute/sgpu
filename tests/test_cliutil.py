import sqlite3

import pytest

from sgpu import _cliutil as cu
from tests.destinations import locked_directory

MODES = ("dry-run", "execute")
IN_MODES = {"--kill": lambda w: w in MODES, "--email": lambda w: w in MODES}


@pytest.mark.parametrize("exc,expected", [
    (sqlite3.OperationalError("disk I/O error"), True),
    (sqlite3.OperationalError("database is locked"), False),
    (sqlite3.DatabaseError("database disk image is malformed"), False),
    (OSError("disk I/O error"), False),
])
def test_stale_read(exc, expected):
    assert cu.stale_read(exc) is expected


def test_a_bare_flag_gets_the_sentinel():
    assert cu.insert_bare_values(["--kill"], IN_MODES) == ["--kill", cu.BARE]


def test_a_flag_with_its_value_is_untouched():
    assert cu.insert_bare_values(["--kill", "execute"], IN_MODES) == ["--kill", "execute"]


def test_a_flag_followed_by_another_flag_is_bare():
    assert cu.insert_bare_values(["--kill", "--email"], IN_MODES) == [
        "--kill", cu.BARE, "--email", cu.BARE]


def test_an_equals_form_already_carries_its_value():
    assert cu.insert_bare_values(["--kill=execute"], IN_MODES) == ["--kill=execute"]


def test_a_word_the_predicate_rejects_is_not_consumed():
    assert cu.insert_bare_values(["--kill", "yes"], IN_MODES) == ["--kill", cu.BARE, "yes"]


def test_a_flag_at_the_end_of_argv_is_bare():
    assert cu.insert_bare_values(["run", "--kill"], IN_MODES) == ["run", "--kill", cu.BARE]


def test_an_untabled_flag_is_left_alone():
    assert cu.insert_bare_values(["--window", "30m"], IN_MODES) == ["--window", "30m"]


def test_reclaim_is_reported_once_per_token():
    seen = []
    cu.insert_bare_values(["--kill", "yes", "--email", "nope"], IN_MODES,
                          on_reclaim=lambda flag, token: seen.append((flag, token)))
    assert seen == [("--kill", "yes"), ("--email", "nope")]


def test_value_of_maps_the_three_states():
    assert cu.value_of(None, bare="dry-run", absent=None) is None
    assert cu.value_of(cu.BARE, bare="dry-run", absent=None) == "dry-run"
    assert cu.value_of("execute", bare="dry-run", absent=None) == "execute"


def test_a_jobid_after_ts_stays_a_jobid():
    table = {"--ts": lambda token: token[-1:] in "smhdw" and token[:-1].isdigit()}
    assert cu.insert_bare_values(["--ts", "12345"], table) == ["--ts", cu.BARE, "12345"]
    assert cu.insert_bare_values(["--ts", "60m"], table) == ["--ts", "60m"]


def test_the_sentinel_cannot_be_typed():
    assert cu.BARE == "\x00bare"
    assert not cu.BARE.isprintable()


def test_a_plain_exit_is_zero():
    assert cu.exit_status(SystemExit()) == 0
    assert cu.exit_status(SystemExit(None)) == 0


def test_an_integer_code_passes_through():
    assert cu.exit_status(SystemExit(2)) == 2


def test_a_message_is_printed_and_becomes_one(capsys):
    assert cu.exit_status(SystemExit("no store at /x (pass --db)")) == 1
    assert "no store at /x (pass --db)" in capsys.readouterr().err


LAYOUTS = [("src", "sgpu", "scope", "config.py"),
           ("src", "sgpu", "sweep", "settings.py"),
           ("src", "sgpu", "view", "settings.py")]


def _module_at(root, layout, marker):
    d = root.joinpath(*layout[:-1])
    d.mkdir(parents=True, exist_ok=True)
    f = d / layout[-1]
    f.write_text("")
    if marker:
        (root / marker).write_text("")
    return str(f)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_checkout_root_needs_the_layout_and_a_marker(layout, tmp_path):
    good = tmp_path / "good"
    assert cu.repo_root(_module_at(good, layout, "pyproject.toml"), *layout) == str(good)
    dotgit = tmp_path / "dotgit"
    assert cu.repo_root(_module_at(dotgit, layout, ".git"), *layout) == str(dotgit)
    assert cu.repo_root(_module_at(tmp_path / "copied", layout, None), *layout) is None


@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_marker_above_the_root_is_never_walked_up_to(layout, tmp_path):
    (tmp_path / ".git").write_text("")
    assert cu.repo_root(_module_at(tmp_path / "inner", layout, None), *layout) is None


def test_an_installed_wheel_has_no_checkout_root(tmp_path):
    d = tmp_path / "site-packages" / "sgpu" / "view"
    d.mkdir(parents=True)
    (d / "settings.py").write_text("")
    (tmp_path / "pyproject.toml").write_text("")
    assert cu.repo_root(str(d / "settings.py"),
                        "src", "sgpu", "view", "settings.py") is None


def test_no_filesystem_is_treated_as_unlockable_by_default(monkeypatch):
    monkeypatch.delenv(cu.NOLOCK_PATHS_ENV, raising=False)
    assert cu.nolock_prefixes() == ()
    assert cu.nolock_by_path("/scratch/lab/x/idle.sqlite3") is False


def test_a_site_names_its_unlockable_filesystems(monkeypatch):
    monkeypatch.setenv(cu.NOLOCK_PATHS_ENV, "/scratch/:/other/mount")
    assert cu.nolock_by_path("/scratch/lab/x/idle.sqlite3") is True
    assert cu.nolock_by_path("/other/mount") is True
    assert cu.nolock_by_path("/other/mountain/idle.sqlite3") is False
    assert cu.nolock_by_path("/home/lab/idle.sqlite3") is False


def test_an_unlockable_filesystem_is_recognised_by_its_real_path(tmp_path, monkeypatch):
    real = tmp_path / "nfs"
    real.mkdir()
    (tmp_path / "alias").symlink_to(real)
    monkeypatch.setenv(cu.NOLOCK_PATHS_ENV, str(tmp_path / "alias"))
    assert cu.nolock_by_path(str(real / "idle.sqlite3")) is True


def test_a_symlink_onto_a_locking_mount_decides_by_where_it_lands(tmp_path):
    real = tmp_path / "store.sqlite3"
    real.write_text("")
    link = tmp_path / "link.sqlite3"
    link.symlink_to(real)
    assert cu.nolock_by_path(str(link)) is cu.nolock_by_path(str(real))


def test_a_relative_path_is_resolved_before_it_is_judged():
    import os
    assert (cu.nolock_by_path("out/idle.sqlite3")
            is cu.nolock_by_path(os.path.abspath("out/idle.sqlite3")))


def test_the_upsert_updates_every_column_that_is_not_a_key():
    sql = cu.upsert("gpu_scrapes", ("cluster", "jobid_raw", "arrived"),
                    ("cluster", "jobid_raw"))
    assert "INSERT INTO gpu_scrapes (cluster, jobid_raw, arrived)" in sql
    assert "ON CONFLICT (cluster, jobid_raw) DO UPDATE SET" in sql
    assert "arrived=excluded.arrived" in sql
    assert "cluster=excluded.cluster" not in sql


def test_the_upsert_has_one_placeholder_per_column():
    sql = cu.upsert("t", ("a", "b", "c"), ("a",))
    assert "VALUES (?, ?, ?)" in sql


def test_the_resolved_classes_are_the_ones_typer_actually_raises():
    import typer

    assert issubclass(typer.BadParameter, cu.UsageError), (
        "the resolved UsageError is not the one typer's own exceptions derive from")
    assert typer.Exit in cu.EXITS
    assert typer.Abort in cu.ABORTS


def test_both_clicks_are_caught_not_just_typers():
    import click

    assert click.UsageError in cu.USAGE_ERRORS
    assert click.exceptions.Exit in cu.EXITS
    assert click.Abort in cu.ABORTS
    assert click.ClickException in cu.CLICK_EXCEPTIONS


def test_the_context_lookup_reads_the_stack_typer_pushed_onto():
    import importlib.util

    getters = [g.__module__ for g in cu._CONTEXT_GETTERS]
    assert "click.globals" in getters, "the standalone stack is never consulted"
    if importlib.util.find_spec("typer._click") is None:
        assert getters == ["click.globals"], "typer < 0.26 has one stack and click owns it"
    else:
        assert getters[0] == "typer._click.globals", (
            "the vendored stack must be tried FIRST -- click's answers None under it")
    assert cu.current_context() is None, "there is no running command in a test"


@pytest.mark.parametrize("text,shown", [
    ("url: https://alice:part/sgpu-sentinel@prom.example.org/api",
     "url: https://***@prom.example.org/api"),
    ("https://alice:p@sgpu-sentinel@prom.example.org", "https://***@prom.example.org"),
    ("alice:part/sgpu-sentinel@prom.example.org", "***@prom.example.org"),
    ("status={'url': 'https://u:sgpu-sentinel@status.example.org'}",
     "status={'url': 'https://***@status.example.org'}"),
    ("a https://u:sgpu-sentinel@h.org/x and https://v:sgpu-sentinel@g.org/y",
     "a https://***@h.org/x and https://***@g.org/y"),
])
def test_a_credential_with_reserved_characters_is_redacted_whole(text, shown):
    assert cu.redact_credentials(text) == shown


@pytest.mark.parametrize("text", [
    "http://prom.example.org:9090/api", "prom.example.org:9090", "owner alice@example.org",
    "connection refused", "Error: see sgpu scope probe",
])
def test_text_without_a_credential_is_left_alone(text):
    assert cu.redact_credentials(text) == text


@pytest.mark.parametrize("path,shown", [
    ("/work/https:/alice:SENTINEL@prom.example.org/db", "/work/***@prom.example.org/db"),
    ("/work/alice:SENTINEL@prom.example.org/db", "/work/***@prom.example.org/db"),
    ("https://alice:SENTINEL@prom.example.org/out", "https://***@prom.example.org/out"),
    ("alice:SENTINEL@prom.example.org/out", "***@prom.example.org/out"),
])
def test_a_path_hides_a_credential_however_it_was_joined_or_normalized(path, shown):
    assert cu.redact_path(path) == shown


@pytest.mark.parametrize("path", [
    "/n/scratch/lab/sweep/idle.sqlite3", "/home/alice@example.org/out", "relative/out",
    "/data/a:b/c", "C:/out",
])
def test_a_path_without_a_credential_is_left_alone(path):
    assert cu.redact_path(path) == path


@pytest.mark.parametrize("value", [
    ["https://alice:SENTINEL@prom.example.org"],
    {"href": "https://alice:SENTINEL@prom.example.org"},
    {"alice:SENTINEL@prom.example.org": True},
    {"outer": [{"inner": ("https://alice:SENTINEL@prom.example.org",)}]},
    "alice:SENTINEL@prom.example.org",
    "/work/alice:SENTINEL@prom.example.org/db",
    {"/work/alice:SENTINEL@prom.example.org/db": ["/work/alice:SENTINEL@prom.example.org"]},
])
def test_a_shown_value_hides_the_credential_of_every_string_in_it(value):
    said = cu.shown(value)
    assert "SENTINEL" not in said
    assert "***@prom.example.org" in said


@pytest.mark.parametrize("value", [
    12345, 2.5, True, None, "color(999)", ["gpu", "sm_act"], {"gpu": False}, ("a", 1),
])
def test_a_shown_value_without_a_credential_reads_as_its_repr(value):
    assert cu.shown(value) == repr(value)


QUOTED_CREDENTIALS = [
    "https://alice:SENTINEL'x@prom.example.org", 'https://alice:SENTINEL"x@prom.example.org',
    "https://alice:SENTINEL x@prom.example.org", "https://alice:SENTINEL\tx@prom.example.org",
    "https://al'ice x:SENTINEL@prom.example.org", "alice:SENTINEL'x@prom.example.org",
    "al ice:SENTINEL x@prom.example.org", "alice@corp:SENTINEL x@prom.example.org",
    "/work/alice:SENTINEL x@prom.example.org/db", "/work/https:/alice:SENTINEL'x@prom.example.org/db",
]


@pytest.mark.parametrize("value", QUOTED_CREDENTIALS)
def test_a_value_hides_a_credential_that_holds_a_quote_or_a_space(value):
    said = cu.redact_value(value)
    assert "SENTINEL" not in said
    assert "***@prom.example.org" in said


@pytest.mark.parametrize("value", QUOTED_CREDENTIALS)
def test_a_shown_value_hides_a_quoted_credential_however_deep(value):
    for nested in ([value], {"href": value}, {value: True}, {"outer": [{"inner": (value,)}]}):
        said = cu.shown(nested)
        assert "SENTINEL" not in said
        assert "***@prom.example.org" in said


@pytest.mark.parametrize("value", [
    "http://prom.example.org:9090/api", "owner alice@example.org", "it's alice@example.org",
    "/home/alice@example.org/out", "/data/a:b/c", "C:/out", "rate:5m @ 1700000000",
])
def test_a_value_without_a_credential_is_left_alone(value):
    assert cu.redact_value(value) == value
    assert cu.shown([value]) == repr([value])


@pytest.mark.parametrize("url", [
    "https://prom.example.org", "http://prom:9090/api/prom", "HTTPS://PROM.EXAMPLE.ORG",
    "https://alice:p%2Fss@prom.example.org", "https://alice:p@ss@prom.example.org",
    "http://[::1]:9090",
])
def test_an_http_url_with_a_host_is_usable(url):
    assert cu.is_http_url(url)


@pytest.mark.parametrize("url", [
    "prom.example.org", "prom.example.org:9090", "alice:secret@prom.example.org",
    "ftp://prom.example.org", "https://", "https://:9090", "https://prom:abc",
    "https://prom:0", "https://prom:70000", "https://alice:part/secret@prom.example.org",
    "https://alice:9090/secret@prom.example.org", "https://prom.example.org /api",
    "https://prom.example.org\n", "https://[::1",
])
def test_a_url_a_request_would_misread_is_not_usable(url):
    assert not cu.is_http_url(url)


def test_an_output_file_needs_a_writable_directory_that_exists(tmp_path):
    (tmp_path / "taken").write_text("")
    locked = locked_directory(tmp_path)
    assert cu.unwritable_file(str(tmp_path / "page.html")) == ""
    assert cu.unwritable_file(str(tmp_path / "taken")) == ""
    assert cu.unwritable_file(str(tmp_path)) == "it is a directory"
    assert cu.unwritable_file(str(tmp_path / "absent" / "page.html")) == (
        "the directory %s does not exist" % (tmp_path / "absent"))
    assert cu.unwritable_file(str(tmp_path / "taken" / "page.html")) == (
        "%s is not a directory" % (tmp_path / "taken"))
    assert cu.unwritable_file(str(locked / "page.html")) == (
        "the directory %s is not writable by you" % locked)


def test_a_replaced_output_file_needs_only_a_directory_it_can_make(tmp_path):
    locked = locked_directory(tmp_path)
    assert cu.unwritable_file(str(tmp_path / "absent" / "r.toml"), replaced=True) == ""
    assert cu.unwritable_file(str(tmp_path), replaced=True) == "it is a directory"
    assert cu.unwritable_file(str(locked / "absent" / "r.toml"), replaced=True) == (
        "the directory %s is not writable by you" % locked)


def test_an_output_directory_is_writable_or_can_be_made(tmp_path):
    (tmp_path / "taken").write_text("")
    locked = locked_directory(tmp_path)
    assert cu.unwritable_directory(str(tmp_path)) == ""
    assert cu.unwritable_directory(str(tmp_path / "absent" / "deeper")) == ""
    assert cu.unwritable_directory(str(tmp_path / "taken")) == (
        "%s is not a directory" % (tmp_path / "taken"))
    assert cu.unwritable_directory(str(tmp_path / "taken" / "deeper")) == (
        "%s is not a directory" % (tmp_path / "taken"))
    assert cu.unwritable_directory(str(locked)) == (
        "the directory %s is not writable by you" % locked)
    assert cu.unwritable_directory(str(locked / "absent")) == (
        "the directory %s is not writable by you" % locked)
