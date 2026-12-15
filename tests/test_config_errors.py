import io
import json
import os
import pathlib
import pwd
import re
import subprocess
import sys

import pytest

from sgpu.scope import config as scope_config
from sgpu.scope import probe
from sgpu.scope.errors import ScopeError
from sgpu.store import settings as store_settings
from sgpu.sweep import email_user, health_gate, kill_jobs, load_store
from sgpu.view import settings as view_settings
from tests import child_env

SECRET_URL = '"https://alice:SENTINEL@prom.example.org"'

URL_FORMS = {
    "list": "[%s]" % SECRET_URL,
    "number": "12345",
    "table": "{ href = %s }" % SECRET_URL,
}

QUOTED_SECRETS = {
    "single-quote": "\"https://alice:SENTINEL'x@prom.example.org\"",
    "double-quote": "'https://alice:SENTINEL\"x@prom.example.org'",
    "space": '"https://alice:SENTINEL x@prom.example.org"',
    "bare-space": '"al ice:SENTINEL x@prom.example.org"',
}

NESTED_FORMS = {"list": "[%s]", "table": "{ href = %s }", "key": "{ %s = 1 }"}


def _sgpu(argv: list[str], first=(), **env: str) -> subprocess.CompletedProcess:
    """``sgpu ARGV`` in a fresh interpreter, with ``env`` added to a child's environment and the
    stand-ins in the folders of ``first`` ahead of the stubs."""
    return subprocess.run([sys.executable, "-m", "sgpu", *argv], capture_output=True, text=True,
                          env=child_env.environment(first=first, USER="someone", **env),
                          timeout=120)


def _said(done: subprocess.CompletedProcess) -> str:
    return done.stdout + done.stderr


@pytest.mark.parametrize("form", sorted(URL_FORMS))
@pytest.mark.parametrize("argv,status", [
    (["scope", "config"], 1),
    (["store", "config"], 2),
    (["view", "config"], 0),
    (["view"], 1),
])
def test_a_malformed_prometheus_url_is_refused_without_its_credential(tmp_path, argv, status,
                                                                      form):
    path = tmp_path / "scope.toml"
    path.write_text("[prometheus]\nurl = %s\n" % URL_FORMS[form])
    done = _sgpu(argv, SGPU_SCOPE_CONFIG=str(path))
    assert "[prometheus] url must be a string" in _said(done)
    assert "SENTINEL" not in _said(done).upper()
    assert "Traceback" not in _said(done)
    assert done.returncode == status


@pytest.mark.parametrize("form", sorted(NESTED_FORMS))
@pytest.mark.parametrize("secret", sorted(QUOTED_SECRETS))
def test_a_credential_holding_a_quote_or_a_space_is_masked_in_a_malformed_value(tmp_path,
                                                                               secret, form):
    path = tmp_path / "scope.toml"
    path.write_text("[prometheus]\nurl = %s\n" % (NESTED_FORMS[form] % QUOTED_SECRETS[secret]))
    done = _sgpu(["scope", "config"], SGPU_SCOPE_CONFIG=str(path))
    said = _masked(done)
    assert "[prometheus] url must be a string" in said
    assert "***@prom.example.org" in said
    assert done.returncode == 1


@pytest.mark.parametrize("form", sorted(URL_FORMS))
@pytest.mark.parametrize("table,key,diagnostic", [
    ("health.status", "url", "[health.status] url"),
    ("mail", "sendmail", "[mail] sendmail must be a string"),
])
def test_a_malformed_sweep_value_is_refused_without_its_credential(tmp_path, form, table, key,
                                                                   diagnostic):
    path = tmp_path / "sweep.toml"
    path.write_text("[%s]\n%s = %s\n" % (table, key, URL_FORMS[form]))
    done = _sgpu(["sweep", "config"], SGPU_SWEEP_CONFIG=str(path))
    assert diagnostic in _said(done)
    assert "SENTINEL" not in _said(done).upper()
    assert "Traceback" not in _said(done)
    assert done.returncode == 2


@pytest.mark.parametrize("form", sorted(URL_FORMS))
def test_a_malformed_store_value_is_refused_without_its_credential(tmp_path, form):
    path = tmp_path / "store.toml"
    path.write_text("[store]\ncollect_to = %s\n" % URL_FORMS[form])
    done = _sgpu(["store", "config"], SGPU_STORE_CONFIG=str(path))
    assert "[store] collect_to must be a string" in _said(done)
    assert "SENTINEL" not in _said(done).upper()
    assert "Traceback" not in _said(done)
    assert done.returncode == 2


SECRET_KEY = '"alice:SENTINEL@prom.example.org"'

SECRET_KEYS = {"plain": SECRET_KEY, **QUOTED_SECRETS}


@pytest.mark.parametrize("key", sorted(SECRET_KEYS))
@pytest.mark.parametrize("argv,variable,body,status", [
    (["scope", "config"], "SGPU_SCOPE_CONFIG", "[eff.floor.%s]\n", 1),
    (["store", "config"], "SGPU_SCOPE_CONFIG", "[thresholds.power_w_by_model]\n%s = \"x\"\n", 2),
    (["view"], "SGPU_SCOPE_CONFIG", "[metrics.dcgm.%s]\nquery = \"Q\"\nreducer = \"x\"\n", 1),
    (["sweep", "config"], "SGPU_SWEEP_CONFIG", "[kill.%s]\nbogus = 1\n", 2),
    (["sweep", "config"], "SGPU_SWEEP_CONFIG", "[kill.%s]\nmax_kills = 1\n", 0),
])
def test_a_credential_written_as_a_key_is_never_printed(tmp_path, argv, variable, body, status,
                                                        key):
    path = tmp_path / "given.toml"
    path.write_text(body.replace("%s", SECRET_KEYS[key]))
    done = _sgpu(argv, **{variable: str(path)})
    assert "***@prom.example.org" in _said(done)
    assert "SENTINEL" not in _said(done).upper()
    assert "Traceback" not in _said(done)
    assert done.returncode == status


def _missing(tmp_path: pathlib.Path) -> pathlib.Path:
    return tmp_path / "absent.toml"


def _unreadable(tmp_path: pathlib.Path) -> pathlib.Path:
    path = tmp_path / "locked.toml"
    path.write_text("")
    path.chmod(0)
    return path


def _invalid(tmp_path: pathlib.Path) -> pathlib.Path:
    path = tmp_path / "broken.toml"
    path.write_text("[store\nwindow = \n")
    return path


PROBLEMS = {"missing": _missing, "unreadable": _unreadable, "invalid": _invalid}

CAUSES = {"unreadable": "cannot read %s: Permission denied",
          "invalid": "cannot parse %s: "}

CONFIG_FILES = [
    (["scope", "config"], "SGPU_SCOPE_CONFIG", 1, "sgpu scope config not found: %s"),
    (["store", "config"], "SGPU_SCOPE_CONFIG", 2, "sgpu scope config not found: %s"),
    (["report", "--show", "table", "-j", "1"], "SGPU_SCOPE_CONFIG", 2,
     "sgpu scope config not found: %s"),
    (["store", "config"], "SGPU_STORE_CONFIG", 2, "cannot read %s: No such file or directory"),
    (["sweep", "config"], "SGPU_SWEEP_CONFIG", 2, "no config file at %s"),
    (["sweep", "config"], "SGPU_SWEEP_HEALTH_CONFIG", 2, "no health gate config file at %s"),
    (["view", "config"], "SGPU_VIEW_CONFIG", 2, "names a file that does not exist: %s"),
]


@pytest.mark.parametrize("problem", sorted(PROBLEMS))
@pytest.mark.parametrize("argv,variable,status,missing", CONFIG_FILES)
def test_a_config_file_that_cannot_be_read_is_named_with_its_cause(tmp_path, argv, variable,
                                                                    status, missing, problem):
    if problem == "unreadable" and os.geteuid() == 0:
        pytest.skip("root reads a file whatever its mode")
    path = PROBLEMS[problem](tmp_path)
    done = _sgpu(argv, **{variable: str(path)})
    expected = (CAUSES.get(problem) or missing) % path
    assert expected in done.stderr
    assert "Traceback" not in _said(done)
    assert done.returncode == status


def test_a_vote_the_tiers_cannot_grade_is_a_configuration_error(tmp_path):
    path = tmp_path / "scope.toml"
    path.write_text('[eff]\nvote = ["power"]\n[eff.floor]\n')
    done = _sgpu(["scope", "config"], SGPU_SCOPE_CONFIG=str(path))
    assert "[eff] vote names 'power' (POWER_W), which the tiers do not grade" in done.stderr
    assert "Traceback" not in _said(done)
    assert done.returncode == 1


@pytest.mark.parametrize("argv,status", [(["scope", "config"], 1), (["store", "config"], 2),
                                         (["view"], 1)])
def test_a_metric_named_like_a_built_in_is_a_configuration_error(tmp_path, argv, status):
    path = tmp_path / "scope.toml"
    path.write_text('[metrics.dcgm.gpu]\nquery = "DCGM_FI_DEV_GPU_UTIL"\n')
    done = _sgpu(argv, SGPU_SCOPE_CONFIG=str(path))
    assert ("[metrics.dcgm.gpu] and the built-in GPU% both answer to the name 'gpu'. To change "
            "how GPU% is read, write [metrics.dcgm.duty_dcgm] instead") in done.stderr
    assert "Traceback" not in _said(done)
    assert done.returncode == status


@pytest.fixture
def unsearchable(tmp_path):
    """A directory without search permission until the test ends; skips the test as root, which
    searches a directory whatever its mode."""
    if os.geteuid() == 0:
        pytest.skip("root searches a directory whatever its mode")
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o600)
    yield locked
    locked.chmod(0o700)


def _scope_search(monkeypatch, searched):
    monkeypatch.setattr(scope_config, "config_search_paths",
                        lambda env=None: tuple(pathlib.Path(p) for p in searched))
    return lambda: scope_config.load_config(env={}).source_path


def _store_search(monkeypatch, searched):
    monkeypatch.delenv(store_settings.CONFIG_ENV, raising=False)
    monkeypatch.setattr(store_settings, "config_search_paths",
                        lambda: tuple(str(p) for p in searched))
    return store_settings.config_path


def _view_search(monkeypatch, searched):
    monkeypatch.delenv(view_settings.ENV_CONFIG, raising=False)
    monkeypatch.setattr(view_settings, "config_search_paths",
                        lambda: tuple(str(p) for p in searched))
    return view_settings.find_config


SEARCHES = {"scope": (_scope_search, ScopeError), "store": (_store_search, ScopeError),
            "view": (_view_search, view_settings.ConfigError)}


@pytest.mark.parametrize("loader", sorted(SEARCHES))
def test_a_config_that_cannot_be_looked_up_is_never_passed_over(tmp_path, monkeypatch,
                                                                unsearchable, loader):
    search, error = SEARCHES[loader]
    preferred = unsearchable / "preferred.toml"
    fallback = tmp_path / "fallback.toml"
    fallback.write_text("")
    find = search(monkeypatch, (preferred, fallback))
    with pytest.raises(error, match="cannot look up %s: Permission denied"
                       % re.escape(str(preferred))):
        find()


@pytest.mark.parametrize("loader", sorted(SEARCHES))
def test_a_config_below_a_file_is_absent_and_passed_over(tmp_path, monkeypatch, loader):
    search, _error = SEARCHES[loader]
    blocker = tmp_path / "blocker"
    blocker.write_text("")
    fallback = tmp_path / "fallback.toml"
    fallback.write_text("")
    assert str(search(monkeypatch, (blocker / "preferred.toml", fallback))()) == str(fallback)


@pytest.mark.parametrize("argv,variable,name,status", [
    (["scope", "config"], "SGPU_SCOPE_CONFIG", "scope.toml", 1),
    (["store", "config"], "SGPU_STORE_CONFIG", "store.toml", 2),
    (["view", "config"], "SGPU_VIEW_CONFIG", "view.toml", 2),
])
def test_a_tool_refuses_a_config_it_cannot_look_up(unsearchable, argv, variable, name, status):
    done = _sgpu(argv, XDG_CONFIG_HOME=str(unsearchable), **{variable: ""})
    assert "cannot look up %s: Permission denied" % (unsearchable / "sgpu" / name) in done.stderr
    assert "Traceback" not in _said(done)
    assert done.returncode == status


SECRET_PATH = "https://alice:SENTINEL@prom.example.org"

BARE_PATH = "alice:SENTINEL@prom.example.org"


def _masked(done: subprocess.CompletedProcess) -> str:
    """The whole output of ``done``, checked to hold no credential and no traceback."""
    said = _said(done)
    assert "SENTINEL" not in said.upper(), said
    assert "Traceback" not in said
    return said


@pytest.mark.parametrize("argv,variable,status", [
    (["scope", "config"], "SGPU_SCOPE_CONFIG", 1),
    (["scope", "config", "--path"], "SGPU_SCOPE_CONFIG", 0),
    (["store", "config"], "SGPU_STORE_CONFIG", 2),
    (["sweep", "config"], "SGPU_SWEEP_CONFIG", 2),
    (["sweep", "config", "path", "store"], "SGPU_SWEEP_CONFIG", 2),
    (["sweep", "config"], "SGPU_SWEEP_HEALTH_CONFIG", 2),
    (["view", "config"], "SGPU_VIEW_CONFIG", 2),
])
def test_a_config_file_named_by_a_url_is_named_without_its_credential(argv, variable, status):
    done = _sgpu(argv, **{variable: SECRET_PATH})
    assert "***@prom.example.org" in _masked(done)
    assert done.returncode == status


SWEEP_PATHS = """\
[paths]
base = "{url}/out"
db = "{bare}/idle.sqlite3"
db_replicas = ["{url}/copy.sqlite3", "{bare}/copy.sqlite3"]
[mail]
recipients_file = "{url}/users.txt"
oauth_credentials = "{bare}/o365.json"
[health]
storage_paths = ["{url}/scratch"]
storage_script = "{bare}/check.sh"
"""

STORE_PATHS = """\
[store]
collect_to = "{url}/archive"
parts_to = "{bare}/parts"
backfill_to = "{url}/backfill"
"""

SCOPE_LOCATIONS = """\
[[store.location]]
path = "{url}/archive"
access = "read-write"
[[store.location]]
path = "{bare}/copy"
access = "read"
"""

PATH_COMMANDS = [
    (["sweep", "config"], {}, 0),
    (["sweep", "config"], {"SGPU_SWEEP_BASE": BARE_PATH, "SGPU_SWEEP_DB": SECRET_PATH}, 0),
    (["sweep", "config", "defaults"], {"SGPU_SWEEP_BASE": SECRET_PATH}, 0),
    (["store", "config"], {}, 0),
] + [(["sweep", "config", "path", name], {}, 2)
     for name in ("output", "store", "replicas", "actions", "notices")
     ] + [(["store", "config", "path", name], {}, 2)
          for name in ("archive", "parts", "backfill", "replicas")]


@pytest.mark.parametrize("argv,extra,status", PATH_COMMANDS,
                         ids=["-".join(argv[:1] + argv[2:]) + ("-env" if extra else "")
                              for argv, extra, _status in PATH_COMMANDS])
def test_a_credential_in_a_configured_path_never_reaches_the_output(tmp_path, argv, extra,
                                                                     status):
    files = {"sweep.toml": SWEEP_PATHS, "store.toml": STORE_PATHS, "scope.toml": SCOPE_LOCATIONS}
    for name, text in files.items():
        (tmp_path / name).write_text(text.format(url=SECRET_PATH, bare=BARE_PATH))
    done = _sgpu(argv, SGPU_SWEEP_CONFIG=str(tmp_path / "sweep.toml"),
                 SGPU_STORE_CONFIG=str(tmp_path / "store.toml"),
                 SGPU_SCOPE_CONFIG=str(tmp_path / "scope.toml"), **extra)
    said = _masked(done)
    assert "***@prom.example.org" in said
    if status:
        assert "holds the user and password of a URL, so it is not printed" in said
    assert done.returncode == status


@pytest.mark.parametrize("argv,status", [(["scope", "config"], 1), (["store", "config"], 2),
                                         (["view", "config"], 0)])
def test_a_credentials_file_path_holding_a_credential_is_named_without_it(tmp_path, argv,
                                                                           status):
    path = tmp_path / "scope.toml"
    path.write_text('[prometheus]\nurl = "http://prom.example.org:9090"\n'
                    'credentials_file = "%s/token"\n' % SECRET_PATH)
    done = _sgpu(argv, SGPU_SCOPE_CONFIG=str(path))
    assert "credentials_file not found: " in _masked(done)
    assert "***@prom.example.org/token" in _said(done)
    assert done.returncode == status


def test_the_jobstats_directory_the_endpoint_came_from_is_named_without_a_credential(tmp_path):
    site = "%s//%s" % (tmp_path, BARE_PATH)
    os.makedirs(site)
    with open(os.path.join(site, "config.py"), "w") as handle:
        handle.write('PROM_SERVER = "http://prom.example.org:9090"\n')
    path = tmp_path / "scope.toml"
    path.write_text('[prometheus]\nsite_prom_config_path = "%s"\n' % site)
    done = _sgpu(["scope", "config"], SGPU_SCOPE_CONFIG=str(path))
    assert "//***@prom.example.org/config.py (jobstats)" in _masked(done)
    assert done.returncode == 0


@pytest.mark.parametrize("problem", ["unreadable", "invalid"])
@pytest.mark.parametrize("argv,status", [(["view", "config"], 0), (["view"], 1)])
def test_the_view_names_a_scope_config_that_cannot_be_read(tmp_path, argv, status, problem):
    if problem == "unreadable" and os.geteuid() == 0:
        pytest.skip("root reads a file whatever its mode")
    path = PROBLEMS[problem](tmp_path)
    done = _sgpu(argv, SGPU_SCOPE_CONFIG=str(path))
    assert CAUSES[problem] % path in _said(done)
    assert "Traceback" not in _said(done)
    assert done.returncode == status


TOML_KEY = '"%s"' % SECRET_PATH

TOML_ERRORS = {
    "duplicate-table": "[KEY]\nwindow = 1\n[KEY]\nwindow = 2\n",
    "redefined-namespace": "[kill.KEY]\n[kill]\nKEY.max_kills = 1\n",
    "immutable-namespace": "KEY = { window = 1 }\nKEY.span = 2\n",
    "inline-duplicate": "table = { KEY = 1, KEY = 2 }\n",
    "duplicate-key": "KEY = 1\nKEY = 2\n",
    "invalid-value": "url = %s\n" % SECRET_PATH,
}

KEY_NAMED = {"duplicate-table", "redefined-namespace", "immutable-namespace", "inline-duplicate"}

TOML_LOADERS = {
    "scope": (["scope", "config"], "SGPU_SCOPE_CONFIG", 1),
    "scope-report": (["report", "--show", "table", "-j", "1"], "SGPU_SCOPE_CONFIG", 2),
    "scope-view": (["view"], "SGPU_SCOPE_CONFIG", 1),
    "store": (["store", "config"], "SGPU_STORE_CONFIG", 2),
    "sweep": (["sweep", "config"], "SGPU_SWEEP_CONFIG", 2),
    "sweep-health": (["sweep", "config"], "SGPU_SWEEP_HEALTH_CONFIG", 2),
    "view": (["view", "config"], "SGPU_VIEW_CONFIG", 2),
    "recipients": (["sweep", "recipients", "check"], "SGPU_SWEEP_RECIPIENTS", 2),
    "oauth-credentials": (["sweep", "email-users", "--check-transport"],
                          "SGPU_SWEEP_O365_CREDENTIALS", 1),
}


def _as_operator(tmp_path: pathlib.Path, argv: list[str],
                 **env: str) -> subprocess.CompletedProcess:
    """``sgpu ARGV`` run by an operator: [operator] users names the account, and sacctmgr knows it
    with no AdminLevel."""
    folder = tmp_path / "operator"
    folder.mkdir()
    sacctmgr = folder / "sacctmgr"
    sacctmgr.write_text("#!/bin/sh\nexit 0\n")
    sacctmgr.chmod(0o755)
    config = folder / "sweep.toml"
    config.write_text('[operator]\nusers = ["%s"]\n' % pwd.getpwuid(os.geteuid()).pw_name)
    return _sgpu(argv, first=[folder], **{"SGPU_SWEEP_CONFIG": str(config), **env})


def _reading(tmp_path: pathlib.Path, argv: list[str], variable: str,
             path: pathlib.Path) -> subprocess.CompletedProcess:
    """``sgpu ARGV`` reading ``path`` as the file that ``variable`` names."""
    if variable != "SGPU_SWEEP_O365_CREDENTIALS":
        return _sgpu(argv, **{variable: str(path)})
    path.chmod(0o600)
    return _as_operator(tmp_path, argv, SGPU_SWEEP_MAIL_TRANSPORT="oauth",
                        SGPU_SWEEP_MAIL_FROM="notices@example.org", **{variable: str(path)})


@pytest.mark.parametrize("error", sorted(TOML_ERRORS))
@pytest.mark.parametrize("loader", sorted(TOML_LOADERS))
def test_a_file_that_is_not_toml_is_refused_without_a_credential_it_holds(tmp_path, loader,
                                                                          error):
    argv, variable, status = TOML_LOADERS[loader]
    path = tmp_path / "given.toml"
    path.write_text(TOML_ERRORS[error].replace("KEY", TOML_KEY))
    done = _reading(tmp_path, argv, variable, path)
    said = _masked(done)
    assert "cannot parse %s: " % path in said
    if error in KEY_NAMED:
        assert "***@prom.example.org" in said
    assert done.returncode == status


@pytest.mark.parametrize("secret", sorted(QUOTED_SECRETS))
@pytest.mark.parametrize("loader,error", [("scope", error) for error in sorted(KEY_NAMED)]
                         + [(loader, "duplicate-table") for loader in sorted(TOML_LOADERS)
                            if loader != "scope"])
def test_a_parse_error_masks_a_credential_holding_a_quote_or_a_space(tmp_path, loader, error,
                                                                    secret):
    argv, variable, status = TOML_LOADERS[loader]
    path = tmp_path / "given.toml"
    path.write_text(TOML_ERRORS[error].replace("KEY", QUOTED_SECRETS[secret]))
    done = _reading(tmp_path, argv, variable, path)
    said = _masked(done)
    assert "cannot parse %s: " % path in said
    assert "***@prom.example.org" in said
    assert done.returncode == status


@pytest.mark.parametrize("loader", ["scope", "sweep", "view"])
def test_a_table_named_by_a_path_with_a_credential_is_named_without_it(tmp_path, loader):
    argv, variable, status = TOML_LOADERS[loader]
    path = tmp_path / "given.toml"
    path.write_text('["/srv/%s/data"]\n["/srv/%s/data"]\n' % (BARE_PATH, BARE_PATH))
    done = _sgpu(argv, **{variable: str(path)})
    assert "/srv/***@prom.example.org/data" in _masked(done)
    assert done.returncode == status


@pytest.mark.parametrize("given", ["file", "flag"])
def test_a_timezone_that_is_not_one_is_refused_without_its_credential(tmp_path, given):
    path = tmp_path / "sweep.toml"
    path.write_text('[query]\ntimezone = %s\n' % TOML_KEY if given == "file" else "")
    flag = ["--timezone", SECRET_PATH] if given == "flag" else []
    store = tmp_path / "store.sqlite3"
    load_store.connect(str(store)).close()
    done = _sgpu(["sweep", "query", "latest", *flag, "--db", str(store)],
                 SGPU_SWEEP_CONFIG=str(path))
    assert "'https://***@prom.example.org' is not a timezone" in _masked(done)
    assert done.returncode == 2


def _credential_folder(tmp_path: pathlib.Path) -> str:
    """A new folder whose path holds a credential, as a URL joined to a path does."""
    folder = "%s//%s" % (tmp_path, BARE_PATH)
    os.makedirs(folder)
    return folder


def _locked(path: str, text: str) -> str:
    with open(path, "w") as handle:
        handle.write(text)
    os.chmod(path, 0)
    return path


@pytest.mark.parametrize("argv", [["scope", "config"], ["view", "preflight"]])
def test_an_unreadable_jobstats_config_is_named_without_a_credential(tmp_path, argv):
    if os.geteuid() == 0:
        pytest.skip("root reads a file whatever its mode")
    site = _credential_folder(tmp_path)
    _locked(os.path.join(site, "config.py"), 'PROM_SERVER = "http://prom.example.org:9090"\n')
    path = tmp_path / "scope.toml"
    path.write_text('[prometheus]\nsite_prom_config_path = "%s"\n' % site)
    done = _sgpu(argv, SGPU_SCOPE_CONFIG=str(path))
    said = _masked(done)
    assert "could not read the site jobstats config from" in said
    assert "Permission denied" in said
    assert done.returncode == 0


@pytest.mark.parametrize("argv,diagnostic,status", [
    (["scope", "plot"], "cannot open %s//***@prom.example.org/capture.csv: ", 1),
    (["view", "--from"], "cannot read %s//***@prom.example.org/capture.csv: ", 2),
])
def test_a_capture_that_cannot_be_opened_is_named_without_a_credential(tmp_path, argv,
                                                                       diagnostic, status):
    done = _sgpu(argv + ["%s//%s/capture.csv" % (tmp_path, BARE_PATH)])
    assert diagnostic % tmp_path in _masked(done)
    assert done.returncode == status


def test_a_capture_that_is_not_a_scope_table_is_named_without_a_credential(tmp_path):
    capture = os.path.join(_credential_folder(tmp_path), "capture.csv")
    with open(capture, "w") as handle:
        handle.write("a,b\n1,2\n")
    done = _sgpu(["view", "--from", capture])
    assert "***@prom.example.org/capture.csv is not `sgpu scope --ts --csv` output" in \
        _masked(done)
    assert done.returncode == 2


UNREADABLE_CAPTURES = [
    pytest.param(b"JOBID,GPU%\n1,\xff50\n", "'utf-8' codec can't decode byte 0xff",
                 id="invalid-utf-8"),
    pytest.param(b"JOBID,GPU%\n1,5\x000\n", "line contains NUL", id="nul-byte",
                 marks=pytest.mark.skipif(sys.version_info >= (3, 11),
                                          reason="csv reads a NUL byte as text from 3.11")),
    pytest.param(bytes(range(256)) * 4, "'utf-8' codec can't decode byte 0x80", id="binary"),
    pytest.param(b"JOBID,GPU%\n1," + b"5" * 200000 + b"\n", "field larger than field limit",
                 id="overlong-field"),
]


@pytest.mark.parametrize("argv,diagnostic,status", [
    (["scope", "plot"],
     "sgpu scope: error: %s//***@prom.example.org/capture.csv is not 'sgpu scope <view> --csv' "
     "output: ", 1),
    (["view", "--outline", "--from"],
     "sgpu view: %s//***@prom.example.org/capture.csv is not `sgpu scope --ts --csv` output: ",
     2),
], ids=["plot", "view"])
@pytest.mark.parametrize("content,cause", UNREADABLE_CAPTURES)
def test_a_capture_that_cannot_be_decoded_or_parsed_is_named_without_a_traceback(
        tmp_path, argv, diagnostic, status, content, cause):
    capture = os.path.join(_credential_folder(tmp_path), "capture.csv")
    with open(capture, "wb") as handle:
        handle.write(content)
    done = _sgpu(argv + [capture], PYTHONUTF8="1")
    assert diagnostic % tmp_path + cause in _masked(done)
    assert done.returncode == status


def test_a_piped_capture_that_cannot_be_decoded_is_refused_without_a_traceback(tmp_path):
    capture = tmp_path / "capture.csv"
    capture.write_bytes(b"JOBID,GPU%\n1,\xff50\n")
    with open(capture, "rb") as piped:
        done = subprocess.run([sys.executable, "-m", "sgpu", "scope", "plot"], stdin=piped,
                              capture_output=True, text=True, timeout=120,
                              env=child_env.environment(USER="someone",
                                                        PYTHONIOENCODING="utf-8:strict"))
    assert ("sgpu scope: error: the input is not 'sgpu scope <view> --csv' output: 'utf-8' "
            "codec can't decode byte 0xff") in _masked(done)
    assert done.returncode == 1


@pytest.mark.parametrize("step,name,record", [
    ("load-jobs", "run.jsonl", {"run_id": "r", "partition": "p", "jobid": "1",
                                "qualified": SECRET_PATH}),
    ("load-actions", "run.health.json", {"run_id": "r", "partition": "p",
                                         "coverage": SECRET_PATH}),
])
def test_a_record_that_cannot_be_loaded_is_refused_without_its_credential(tmp_path, step, name,
                                                                          record):
    path = tmp_path / name
    path.write_text(json.dumps(record) + "\n")
    done = _as_operator(tmp_path, ["sweep", step, str(path), "--db",
                                   str(tmp_path / "store.sqlite3")])
    said = _masked(done)
    assert "%s failed: " % name in said
    assert "***@prom.example.org" in said
    assert done.returncode == 1


def test_a_snapshot_that_is_not_an_object_is_refused_without_its_credential(tmp_path):
    path = tmp_path / "run.health.json"
    path.write_text(json.dumps(SECRET_PATH))
    done = _as_operator(tmp_path, ["sweep", "health-gate", str(path), "--db",
                                   str(tmp_path / "absent.sqlite3")])
    said = _masked(done)
    assert 'the snapshot is "https://***@prom.example.org", not a JSON object' in said
    assert "unhealthy" in said
    assert done.returncode == 0


def _hidden(text: str) -> str:
    """``text``, checked to name the credential's host and not the credential."""
    assert "SENTINEL" not in text.upper(), text
    assert "***@prom.example.org" in text, text
    return text


def test_the_endpoint_error_of_an_unreadable_jobstats_config_holds_no_credential(tmp_path):
    if os.geteuid() == 0:
        pytest.skip("root reads a file whatever its mode")
    site = _credential_folder(tmp_path)
    _locked(os.path.join(site, "config.py"), 'PROM_SERVER = "http://prom.example.org:9090"\n')
    path = tmp_path / "scope.toml"
    path.write_text('[prometheus]\nsite_prom_config_path = "%s"\n' % site)
    with pytest.raises(ScopeError) as raised:
        scope_config.resolve_prometheus(scope_config.load_config(str(path)))
    assert "Permission denied" in _hidden(str(raised.value))


def test_a_malformed_snapshot_field_is_named_without_its_credential():
    reasons = health_gate.malformed({"run_id": "r", "partition": "p", "coverage": SECRET_PATH})
    assert any('coverage is "https://***@prom.example.org", not a finite number' in reason
               for reason in reasons), reasons
    assert "SENTINEL" not in " ".join(reasons).upper()


def test_a_snapshot_that_cannot_be_read_is_named_without_a_credential(tmp_path):
    if os.geteuid() == 0:
        pytest.skip("root reads a file whatever its mode")
    folder = _credential_folder(tmp_path)
    _locked(os.path.join(folder, "run.health.json"), "{}")
    found, why = kill_jobs.health_for(os.path.join(folder, "run.jsonl"))
    assert found is None
    assert "PermissionError" in _hidden(why)


def test_a_records_file_that_cannot_be_read_is_named_without_a_credential(tmp_path):
    if os.geteuid() == 0:
        pytest.skip("root reads a file whatever its mode")
    folder = _credential_folder(tmp_path)
    batch = "2026-11-12T00:00:00Z"
    _locked(os.path.join(folder, "email_%s.jsonl" % email_user.stamp(batch)), "{}\n")
    with pytest.raises(email_user.UnreadableHistory) as raised:
        email_user.sent_before(folder, batch)
    assert "Permission denied" in _hidden(str(raised.value))


def test_unknown_recipients_that_cannot_be_recorded_are_named_without_a_credential(tmp_path,
                                                                                   capsys):
    path = os.path.join(_credential_folder(tmp_path), "unknown.toml")
    with open(path, "w") as handle:
        handle.write(TOML_ERRORS["duplicate-table"].replace("KEY", TOML_KEY))
    assert email_user.note_unknown(["someone"], path) is None
    assert "could not record the unknown recipients" in _hidden(capsys.readouterr().err)


def _bare_folder(tmp_path: pathlib.Path) -> str:
    """A new folder whose path holds a credential after a single ``/``."""
    folder = tmp_path / BARE_PATH
    folder.mkdir()
    return str(folder)


def test_a_jobstats_folder_without_its_config_is_named_without_a_credential(tmp_path):
    path = tmp_path / "scope.toml"
    path.write_text('[prometheus]\nsite_prom_config_path = "%s"\n' % _bare_folder(tmp_path))
    with pytest.raises(ScopeError) as raised:
        scope_config.resolve_prometheus(scope_config.load_config(str(path)))
    assert "no jobstats config.py found in" in _hidden(str(raised.value))


@pytest.mark.parametrize("mode,diagnostic", [
    (0o644, "is world-readable"),
    (0o640, "is group-readable"),
    (None, "There is no file at"),
])
def test_a_credentials_file_is_named_without_a_credential_in_its_path(tmp_path, mode,
                                                                       diagnostic):
    path = pathlib.Path(_bare_folder(tmp_path)) / "o365.toml"
    if mode is not None:
        path.write_text("")
        path.chmod(mode)
    done = _as_operator(tmp_path, ["sweep", "email-users", "--check-transport"],
                        SGPU_SWEEP_O365_CREDENTIALS=str(path), SGPU_SWEEP_MAIL_TRANSPORT="oauth",
                        SGPU_SWEEP_MAIL_FROM="notices@example.org")
    said = _masked(done)
    assert diagnostic in said
    assert "credentials: %s/***@prom.example.org/o365.toml" % tmp_path in said
    assert done.returncode == 1


@pytest.mark.parametrize("text", [None, "[store\n", "[prometheus]\n"])
def test_the_probe_names_its_config_file_without_a_credential(tmp_path, text):
    path = os.path.join(_bare_folder(tmp_path), "scope.toml")
    if text is not None:
        with open(path, "w") as handle:
            handle.write(text)
    out = io.StringIO()
    probe.check_config(out, path)
    assert "%s/***@prom.example.org/scope.toml" % tmp_path in _hidden(out.getvalue())


def test_a_capture_that_matches_nothing_is_named_without_a_credential(tmp_path):
    capture = os.path.join(_bare_folder(tmp_path), "capture.csv")
    with open(capture, "w") as handle:
        handle.write("JOBID,STATE\n")
    done = _sgpu(["view", "--from", capture, "--summary"])
    assert "(nothing matched file %s/***@prom.example.org/capture.csv)" % tmp_path in \
        _masked(done)
    assert done.returncode == 0


@pytest.mark.parametrize("step", ["load-jobs", "load-actions"])
def test_a_file_loaded_but_not_marked_is_named_without_a_credential(tmp_path, step):
    if os.geteuid() == 0:
        pytest.skip("root writes into a folder whatever its mode")
    folder = _bare_folder(tmp_path)
    path = os.path.join(folder, "run.jsonl")
    with open(path, "w"):
        pass
    os.chmod(folder, 0o555)
    try:
        done = _as_operator(tmp_path, ["sweep", step, path, "--db",
                                       str(tmp_path / "store.sqlite3")])
    finally:
        os.chmod(folder, 0o755)
    assert "run.jsonl loaded but could not be marked (Permission denied)" in _masked(done)
    assert done.returncode == 0


def test_the_gate_names_a_partition_without_a_credential(tmp_path):
    path = tmp_path / "run.health.json"
    path.write_text(json.dumps({"run_id": "r", "partition": "/srv/%s" % BARE_PATH}))
    done = _as_operator(tmp_path, ["sweep", "health-gate", str(path), "--db",
                                   str(tmp_path / "absent.sqlite3")])
    assert "health-gate: /srv/***@prom.example.org; unhealthy" in _masked(done)
    assert done.returncode == 0
