import pathlib

import pytest

from sgpu.scope import config as config_module
from sgpu.scope import cpu, dcgm
from sgpu.scope.config import (
    Config,
    Defaults,
    Thresholds,
    example_config_text,
    floor_band,
    load_config,
    power_floors,
    resolve_prometheus,
)
from sgpu.scope.errors import ScopeError
from tests.digits import spelled

_REAL_REPO_ROOT = config_module._repo_root

CONFIG_TOML = """\
[prometheus]
url = "https://file.example/api/prom"
sampling_period = 30
site_prom_config_path = "/opt/jobstats"

[thresholds]
power_w = 250

[thresholds.summary.wasteful]
default = 5
cpu = 7
[thresholds.summary.inefficient]
default = 40
[thresholds.summary.improvement]
default = 60
[thresholds.summary.average]
default = 90

[thresholds.timeslice.wasteful]
default = 3

[defaults]
workers = 4
timeout = 15
"""


@pytest.mark.parametrize("text", spelled("5m"), ids=ascii)
def test_a_duration_in_digits_other_than_ascii_is_refused(text):
    with pytest.raises(ScopeError, match="invalid duration"):
        config_module.parse_duration(text)


@pytest.mark.parametrize("text", ["1e308d", "36501d", "99999999999999999999d", "9" * 400 + "s",
                                  "9" * 5000 + "d"], ids=lambda text: text[:24])
def test_a_duration_longer_than_any_window_is_refused(text):
    with pytest.raises(ScopeError, match="invalid duration"):
        config_module.parse_duration(text)


def test_the_longest_duration_is_accepted_with_or_without_leading_zeros():
    assert config_module.parse_duration("36500d") == 36500 * 86400
    assert config_module.parse_duration("0" * 40 + "36500d") == 36500 * 86400
    assert config_module.parse_duration("0s") == 0


@pytest.mark.parametrize("colour", spelled("color(12)"), ids=ascii)
def test_a_colour_number_in_digits_other_than_ascii_is_no_colour(colour):
    assert not config_module.valid_colour(colour)


def test_defaults_when_no_file(tmp_path):
    cfg = load_config(env={"XDG_CONFIG_HOME": str(tmp_path)})
    assert cfg.prometheus_url is None
    assert cfg.sampling_period == 60
    assert cfg.defaults.workers == 8
    assert cfg.thresholds.edges() == (2, 10, 20, 40)
    assert cfg.timeslice_thresholds.edges() == (2, 10, 20, 40)
    assert cfg.thresholds.power_w == 100


def test_load_from_file(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(CONFIG_TOML)
    cfg = load_config(path=str(path), env={})
    assert cfg.prometheus_url == "https://file.example/api/prom"
    assert cfg.sampling_period == 30
    assert cfg.sampling_period_explicit is True
    assert cfg.site_prom_config_path == "/opt/jobstats"
    assert cfg.thresholds.edges() == (5, 40, 60, 90)
    assert cfg.thresholds.edges("CPU%") == (7, 40, 60, 90)
    assert cfg.thresholds.power_w == 250
    assert cfg.defaults == Defaults(workers=4, timeout=15.0)


def test_the_two_views_are_independent(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(CONFIG_TOML)
    cfg = load_config(path=str(path), env={})
    assert cfg.timeslice_thresholds.edges() == (3, 10, 20, 40)
    assert cfg.timeslice_thresholds.edges("CPU%") == (3, 10, 20, 40)
    assert cfg.timeslice_thresholds.power_w == 250


def test_a_view_left_out_keeps_the_built_in_edges(tmp_path, capsys):
    path = tmp_path / "c.toml"
    path.write_text("[thresholds.summary.wasteful]\ncpu = 5\n")
    cfg = load_config(str(path))
    assert cfg.thresholds.edge("wasteful", "CPU%") == 5
    assert cfg.timeslice_thresholds.edge("wasteful", "CPU%") == 2
    err = capsys.readouterr().err
    assert "[thresholds.summary] is set but [thresholds.timeslice] is not" in err


def test_both_views_set_says_nothing(tmp_path, capsys):
    path = tmp_path / "c.toml"
    path.write_text("[thresholds.summary.wasteful]\ncpu = 5\n"
                    "[thresholds.timeslice.wasteful]\ncpu = 8\n")
    load_config(str(path))
    assert "is not" not in capsys.readouterr().err


def test_env_overrides_url(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(CONFIG_TOML)
    cfg = load_config(path=str(path), env={"SGPU_SCOPE_PROM_URL": "https://env.example/api/prom"})
    assert cfg.prometheus_url == "https://env.example/api/prom"


def test_config_env_var_selects_file(tmp_path):
    path = tmp_path / "custom.toml"
    path.write_text(CONFIG_TOML)
    cfg = load_config(env={"SGPU_SCOPE_CONFIG": str(path)})
    assert cfg.sampling_period == 30


def test_missing_explicit_file_raises():
    with pytest.raises(ScopeError):
        load_config(path="/nonexistent/sgpu scope/config.toml", env={})


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr(config_module, "_repo_root", lambda: root)
    return root


def test_tracked_scope_toml_is_read(repo, tmp_path):
    (repo / "scope.toml").write_text("[defaults]\nworkers = 3\n")
    cfg = load_config(env={"XDG_CONFIG_HOME": str(tmp_path / "xdg")})
    assert cfg.defaults.workers == 3
    assert cfg.source_path == repo / "scope.toml"


def test_local_override_beats_tracked_scope_toml(repo, tmp_path):
    (repo / "scope.toml").write_text("[defaults]\nworkers = 3\n")
    (repo / "scope.local.toml").write_text("[defaults]\nworkers = 9\n")
    cfg = load_config(env={"XDG_CONFIG_HOME": str(tmp_path / "xdg")})
    assert cfg.defaults.workers == 9
    assert cfg.source_path == repo / "scope.local.toml"


def test_repo_tier_beats_the_per_user_path(repo, tmp_path):
    xdg = tmp_path / "xdg" / "sgpu"
    xdg.mkdir(parents=True)
    (xdg / "scope.toml").write_text("[defaults]\nworkers = 5\n")
    (repo / "scope.toml").write_text("[defaults]\nworkers = 3\n")
    cfg = load_config(env={"XDG_CONFIG_HOME": str(tmp_path / "xdg")})
    assert cfg.defaults.workers == 3


def test_env_var_beats_every_repo_tier(repo, tmp_path):
    (repo / "scope.local.toml").write_text("[defaults]\nworkers = 9\n")
    named = tmp_path / "named.toml"
    named.write_text("[defaults]\nworkers = 7\n")
    cfg = load_config(env={"SGPU_SCOPE_CONFIG": str(named)})
    assert cfg.defaults.workers == 7


def test_per_user_path_is_the_fallback_when_no_repo_file_exists(repo, tmp_path):
    xdg = tmp_path / "xdg" / "sgpu"
    xdg.mkdir(parents=True)
    (xdg / "scope.toml").write_text("[defaults]\nworkers = 5\n")
    cfg = load_config(env={"XDG_CONFIG_HOME": str(tmp_path / "xdg")})
    assert cfg.defaults.workers == 5


def test_no_repo_means_the_search_is_what_it_always_was(tmp_path):
    paths = config_module.config_search_paths(env={"XDG_CONFIG_HOME": str(tmp_path)})
    assert paths == (tmp_path / "sgpu" / "scope.toml",)


def _installed_at(tmp_path, monkeypatch, *, marker=None):
    pkg = (tmp_path / "venv" / "lib" / "python3" / "site-packages" / "sgpu" / "scope")
    pkg.mkdir(parents=True)
    if marker is not None:
        (tmp_path / "venv" / marker).write_text("[project]\nname = 'other'\n")
    monkeypatch.setattr(config_module, "__file__", str(pkg / "config.py"))
    return _REAL_REPO_ROOT()


def test_repo_root_ignores_a_stray_marker_above_the_install(tmp_path, monkeypatch):
    assert _installed_at(tmp_path, monkeypatch, marker="pyproject.toml") is None
    assert _installed_at(tmp_path / "b", monkeypatch, marker=".git") is None


def test_repo_root_is_none_for_a_wheel_install(tmp_path, monkeypatch):
    assert _installed_at(tmp_path, monkeypatch) is None


def test_repo_root_finds_a_real_checkout(tmp_path, monkeypatch):
    root = tmp_path / "clone"
    (root / "src" / "sgpu" / "scope").mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname = 'sgpu'\n")
    monkeypatch.setattr(config_module, "__file__",
                        str(root / "src" / "sgpu" / "scope" / "config.py"))
    assert _REAL_REPO_ROOT() == root


def test_init_target_is_the_ignored_tier_not_the_tracked_one(repo):
    assert config_module.init_target_path(env={}) == repo / "scope.local.toml"


def test_init_target_honours_the_env_var(repo, tmp_path):
    named = tmp_path / "named.toml"
    assert config_module.init_target_path(env={"SGPU_SCOPE_CONFIG": str(named)}) == named


def _creds(tmp_path, text="user:tok", mode=0o600):
    path = tmp_path / "prom_creds"
    path.write_text(text)
    path.chmod(mode)
    return path


def _with_creds(tmp_path, creds, url="https://prom.example.net/api/prom"):
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('[prometheus]\nurl = "%s"\ncredentials_file = "%s"\n'
                        % (url, creds))
    return cfg_file


def test_credentials_file_is_spliced_into_the_netloc(tmp_path):
    _creds(tmp_path)
    cfg = load_config(path=str(_with_creds(tmp_path, "prom_creds")), env={})
    assert cfg.prometheus_url == "https://user:tok@prom.example.net/api/prom"
    assert cfg.prometheus_from == "[prometheus] url + credentials_file"


def test_credentials_file_resolves_beside_the_config_not_the_cwd(tmp_path):
    (tmp_path / "secrets").mkdir()
    creds = tmp_path / "secrets" / "prom_creds"
    creds.write_text("user:tok")
    creds.chmod(0o600)
    cfg = load_config(path=str(_with_creds(tmp_path, "secrets/prom_creds")), env={})
    assert cfg.prometheus_url == "https://user:tok@prom.example.net/api/prom"


def test_a_group_readable_credentials_file_is_refused(tmp_path):
    _creds(tmp_path, mode=0o640)
    with pytest.raises(ScopeError, match="chmod 600"):
        load_config(path=str(_with_creds(tmp_path, "prom_creds")), env={})


def test_a_credentials_file_holding_a_whole_url_is_refused(tmp_path):
    _creds(tmp_path, text="https://user:tok@prom.example.net/api/prom")
    with pytest.raises(ScopeError, match="looks like a URL"):
        load_config(path=str(_with_creds(tmp_path, "prom_creds")), env={})


def test_an_empty_credentials_file_is_refused(tmp_path):
    _creds(tmp_path, text="   \n")
    with pytest.raises(ScopeError, match="empty"):
        load_config(path=str(_with_creds(tmp_path, "prom_creds")), env={})


def test_a_missing_credentials_file_is_refused(tmp_path):
    with pytest.raises(ScopeError, match="not found"):
        load_config(path=str(_with_creds(tmp_path, "prom_creds")), env={})


def test_two_sources_for_one_secret_are_refused(tmp_path):
    _creds(tmp_path)
    cfg_file = _with_creds(tmp_path, "prom_creds",
                           url="https://u:t@prom.example.net/api/prom")
    with pytest.raises(ScopeError, match="already embeds a credential"):
        load_config(path=str(cfg_file), env={})


def test_credentials_file_without_a_url_is_refused(tmp_path):
    _creds(tmp_path)
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('[prometheus]\ncredentials_file = "prom_creds"\n')
    with pytest.raises(ScopeError, match="url is not"):
        load_config(path=str(cfg_file), env={})


def test_a_schemeless_url_with_credentials_file_is_refused(tmp_path):
    _creds(tmp_path)
    with pytest.raises(ScopeError, match="must include a scheme"):
        load_config(path=str(_with_creds(tmp_path, "prom_creds",
                                         url="prom.example.net/api/prom")), env={})


def test_env_url_wins_over_credentials_file_and_says_so(tmp_path, capsys):
    _creds(tmp_path)
    cfg = load_config(path=str(_with_creds(tmp_path, "prom_creds")),
                      env={"SGPU_SCOPE_PROM_URL": "https://env.example/api/prom"})
    assert cfg.prometheus_url == "https://env.example/api/prom"
    assert "credentials_file is not being read" in capsys.readouterr().err


def test_the_spliced_url_still_redacts(tmp_path):
    _creds(tmp_path)
    cfg = load_config(path=str(_with_creds(tmp_path, "prom_creds")), env={})
    assert config_module.redact_url(cfg.prometheus_url) == \
        "https://***@prom.example.net/api/prom"


SENTINEL = "sgpu-sentinel-0451"


@pytest.mark.parametrize("token,encoded", [
    ("part/" + SENTINEL, "part%2F" + SENTINEL),
    ("to:ken/" + SENTINEL, "to%3Aken%2F" + SENTINEL),
    ("50%off/" + SENTINEL, "50%25off%2F" + SENTINEL),
])
def test_reserved_characters_in_a_credential_are_percent_encoded(tmp_path, token, encoded):
    import base64

    import requests

    _creds(tmp_path, text="alice:%s" % token)
    cfg = load_config(path=str(_with_creds(tmp_path, "prom_creds")), env={})
    url, _period = resolve_prometheus(cfg)
    assert url == "https://alice:%s@prom.example.net/api/prom" % encoded
    sent = requests.Request("GET", url + "/api/v1/query").prepare().headers["Authorization"]
    assert base64.b64decode(sent.split()[1]).decode() == "alice:%s" % token
    assert config_module.redact_url(url) == "https://***@prom.example.net/api/prom"


def test_a_credential_holding_an_at_sign_is_refused_without_repeating_it(tmp_path):
    _creds(tmp_path, text="alice:p@" + SENTINEL)
    with pytest.raises(ScopeError) as caught:
        load_config(path=str(_with_creds(tmp_path, "prom_creds")), env={})
    assert "must not contain '@'" in str(caught.value)
    assert SENTINEL not in str(caught.value)


def test_a_credential_without_a_colon_is_refused_without_repeating_it(tmp_path):
    _creds(tmp_path, text=SENTINEL)
    with pytest.raises(ScopeError) as caught:
        load_config(path=str(_with_creds(tmp_path, "prom_creds")), env={})
    assert "USER:TOKEN" in str(caught.value)
    assert SENTINEL not in str(caught.value)


def test_a_schemeless_url_is_refused_without_repeating_its_credential(tmp_path):
    _creds(tmp_path)
    url = "alice:%s@prom.example.net/api/prom" % SENTINEL
    with pytest.raises(ScopeError) as caught:
        load_config(path=str(_with_creds(tmp_path, "prom_creds", url=url)), env={})
    assert "must include a scheme" in str(caught.value)
    assert SENTINEL not in str(caught.value)
    assert "***@prom.example.net/api/prom" in str(caught.value)


def test_a_credential_after_a_slash_in_url_is_still_a_second_secret(tmp_path):
    _creds(tmp_path)
    url = "https://alice:part/%s@prom.example.net/api/prom" % SENTINEL
    with pytest.raises(ScopeError) as caught:
        load_config(path=str(_with_creds(tmp_path, "prom_creds", url=url)), env={})
    assert "already embeds a credential" in str(caught.value)
    assert SENTINEL not in str(caught.value)


@pytest.mark.parametrize("url", [
    "https://alice:part/%s@prom.example.org/api/prom" % SENTINEL,
    "https://alice:9090/%s@prom.example.org/api/prom" % SENTINEL,
    "https://alice:%s?x@prom.example.org/api/prom" % SENTINEL,
    "alice:%s@prom.example.org/api/prom" % SENTINEL,
    "%s@prom.example.org" % SENTINEL,
])
def test_an_endpoint_a_request_would_misread_is_refused_redacted(tmp_path, url):
    empty = tmp_path / "scope.toml"
    empty.write_text("")
    cfg = load_config(path=str(empty), env={"SGPU_SCOPE_PROM_URL": url})
    with pytest.raises(ScopeError) as caught:
        resolve_prometheus(cfg)
    message = str(caught.value)
    assert "from $SGPU_SCOPE_PROM_URL" in message and "http:// or https://" in message
    assert SENTINEL not in message
    assert "***@prom.example.org" in message


def test_a_jobstats_endpoint_is_checked_the_same_way(tmp_path):
    site = tmp_path / "bin"
    site.mkdir()
    (site / "config.py").write_text('PROM_SERVER = "site.example.org:9090"\n')
    with pytest.raises(ScopeError) as caught:
        resolve_prometheus(_cfg(site_prom_config_path=str(site)))
    assert "config.py (jobstats)" in str(caught.value)
    assert "site.example.org:9090" in str(caught.value)


def test_the_renamed_prometheus_key_is_refused_with_its_new_name(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[prometheus]\nsite_jobstats_config_path = "/opt/jobstats"\n')
    with pytest.raises(ScopeError) as raised:
        load_config(path=str(path), env={})
    assert str(raised.value) == (
        "[prometheus] site_jobstats_config_path has been renamed to site_prom_config_path and"
        " the old name is not read. Rename the key in %s; the value is unchanged." % path)


def test_the_renamed_prometheus_key_message_masks_a_credential_in_the_path(tmp_path):
    folder = tmp_path / "alice:SENTINEL@prom.example.org"
    folder.mkdir()
    path = folder / "config.toml"
    path.write_text('[prometheus]\nsite_jobstats_config_path = "/opt/jobstats"\n')
    with pytest.raises(ScopeError) as raised:
        load_config(path=str(path), env={})
    assert "Rename the key in" in str(raised.value)
    assert "SENTINEL" not in str(raised.value)


def _cfg(**kw):
    base = dict(prometheus_url=None, sampling_period=60, sampling_period_explicit=False,
                site_prom_config_path=None,
                thresholds=Thresholds(),
                defaults=Defaults(8, 60.0, 180))
    base.update(kw)
    return Config(**base)


def test_resolve_prometheus_direct_url():
    assert resolve_prometheus(_cfg(prometheus_url="http://p:9090")) == ("http://p:9090", 60)


def test_resolve_prometheus_missing_raises(monkeypatch):
    monkeypatch.setattr(config_module, "_discover_site_jobstats_dir", lambda: None)
    with pytest.raises(ScopeError):
        resolve_prometheus(_cfg())


def test_resolve_prometheus_site_import(monkeypatch):
    monkeypatch.setattr(config_module, "_read_site_prometheus",
                        lambda path, required=True: ("http://site:9090", 30))
    cfg = _cfg(site_prom_config_path="/opt/jobstats")
    assert resolve_prometheus(cfg) == ("http://site:9090", 30)


def test_resolve_prometheus_site_keeps_explicit_period(monkeypatch):
    monkeypatch.setattr(config_module, "_read_site_prometheus",
                        lambda path, required=True: ("http://site:9090", 30))
    cfg = _cfg(site_prom_config_path="/opt/jobstats",
               sampling_period=120, sampling_period_explicit=True)
    assert resolve_prometheus(cfg) == ("http://site:9090", 120)


def test_resolve_prometheus_auto_discovers_site(monkeypatch, tmp_path):
    (tmp_path / "config.py").write_text("PROM_SERVER='http://auto:9090'\nSAMPLING_PERIOD=45\n")
    monkeypatch.setattr(config_module, "_discover_site_jobstats_dir", lambda: str(tmp_path))
    assert resolve_prometheus(_cfg()) == ("http://auto:9090", 45)


def test_resolve_prometheus_explicit_site_overrides_discovery(monkeypatch, tmp_path):
    discovered = tmp_path / "discovered"
    discovered.mkdir()
    (discovered / "config.py").write_text("PROM_SERVER='http://discovered:9090'\n")
    explicit_dir = tmp_path / "explicit"
    explicit_dir.mkdir()
    (explicit_dir / "config.py").write_text("PROM_SERVER='http://explicit:9090'\n")
    monkeypatch.setattr(config_module, "_discover_site_jobstats_dir", lambda: str(discovered))
    url, _ = resolve_prometheus(_cfg(site_prom_config_path=str(explicit_dir)))
    assert url == "http://explicit:9090"


def test_the_effective_sampling_period_is_the_one_the_endpoint_resolves(monkeypatch, tmp_path):
    (tmp_path / "config.py").write_text("PROM_SERVER='http://site:9090'\nSAMPLING_PERIOD=30\n")
    monkeypatch.setattr(config_module, "_discover_site_jobstats_dir", lambda: None)
    site = str(tmp_path)
    assert config_module.effective_sampling_period(_cfg(site_prom_config_path=site)) == 30
    assert config_module.effective_sampling_period(
        _cfg(site_prom_config_path=site, sampling_period=120,
             sampling_period_explicit=True)) == 120
    assert config_module.effective_sampling_period(
        _cfg(site_prom_config_path=site, prometheus_url="http://p:9090")) == 60


def test_without_an_endpoint_the_effective_sampling_period_is_the_configured_one(monkeypatch):
    monkeypatch.setattr(config_module, "_discover_site_jobstats_dir", lambda: None)
    with pytest.raises(ScopeError):
        resolve_prometheus(_cfg(sampling_period=45))
    assert config_module.effective_sampling_period(_cfg(sampling_period=45)) == 45


def test_discover_site_jobstats_dir(monkeypatch):
    monkeypatch.setattr(config_module.shutil, "which",
                        lambda name: "/opt/jobstats/bin/jobstats" if name == "jobstats" else None)
    assert config_module._discover_site_jobstats_dir() == "/opt/jobstats/bin"
    monkeypatch.setattr(config_module.shutil, "which", lambda name: None)
    assert config_module._discover_site_jobstats_dir() is None


def test_read_site_prometheus_reads_module(tmp_path):
    (tmp_path / "config.py").write_text("PROM_SERVER='http://site:9090'\nSAMPLING_PERIOD=30\n")
    url, sp = config_module._read_site_prometheus(str(tmp_path))
    assert url == "http://site:9090"
    assert sp == 30


def test_read_site_prometheus_reads_by_path_not_sys_path(tmp_path, monkeypatch):
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    (decoy / "config.py").write_text("PROM_SERVER='http://decoy:9090'\n")
    monkeypatch.syspath_prepend(str(decoy))
    target = tmp_path / "target"
    target.mkdir()
    (target / "config.py").write_text("PROM_SERVER='http://target:9090'\n")
    url, _ = config_module._read_site_prometheus(str(target))
    assert url == "http://target:9090"


def test_read_site_prometheus_strict_missing_raises(tmp_path):
    with pytest.raises(ScopeError):
        config_module._read_site_prometheus(str(tmp_path))


def test_read_site_prometheus_lenient_missing(tmp_path):
    assert config_module._read_site_prometheus(str(tmp_path), required=False) == (None, None)


def test_read_site_prometheus_missing_prom_server(tmp_path):
    (tmp_path / "config.py").write_text("SAMPLING_PERIOD=30\n")
    assert config_module._read_site_prometheus(str(tmp_path)) == (None, 30)


def test_the_site_jobstats_config_is_read_and_never_run(tmp_path):
    marker = tmp_path / "ran"
    (tmp_path / "config.py").write_text(
        "open(%r, 'w').write('ran')\nPROM_SERVER = 'http://site:9090'\n"
        "SAMPLING_PERIOD: int = 30\n" % str(marker))
    assert config_module._read_site_prometheus(str(tmp_path)) == ("http://site:9090", 30)
    assert not marker.exists()


def test_a_computed_prom_server_is_not_used(tmp_path):
    (tmp_path / "config.py").write_text(
        "HOST = 'site'\nPROM_SERVER = 'http://%s:9090' % HOST\nSAMPLING_PERIOD = True\n")
    assert config_module._read_site_prometheus(str(tmp_path)) == (None, None)


def test_an_unparsable_site_config_is_an_error_only_when_it_was_named(tmp_path):
    (tmp_path / "config.py").write_text("PROM_SERVER = (\n")
    with pytest.raises(ScopeError, match="could not read the site jobstats config"):
        config_module._read_site_prometheus(str(tmp_path))
    assert config_module._read_site_prometheus(str(tmp_path), required=False) == (None, None)


def test_the_default_edges_cover_every_percent_metric():
    t = Thresholds()
    for header in ("GPU%", "CPU%", "MEM%", "GMEM%", "SM_ACT%", "OCC%", "DRAM%"):
        assert t.tier(header, 9) == "inefficient"
        assert t.grade(header, 1) == "red"
        assert t.grade(header, 9) == "red"
        assert t.grade(header, 15) == "yellow"
        assert t.grade(header, 25) == "green"
        assert t.grade(header, 60) == "green"
    assert t.grade("RUNTIME", 5) == ""


def test_a_metric_is_graded_by_its_own_edges():
    t = Thresholds(by_metric={"CPU%": {"wasteful": 5.0}})
    assert t.tier("CPU%", 4.0) == "wasteful"
    assert t.tier("GPU%", 4.0) == "inefficient"
    assert t.edge("wasteful", "CPU%") == 5 and t.edge("wasteful", "GPU%") == 2


def test_a_metric_naming_some_edges_falls_back_for_the_rest():
    t = Thresholds(by_metric={"CPU%": {"wasteful": 5.0}})
    assert t.edges("CPU%") == (5, 10, 20, 40)


def test_partial_defaults_are_filled_in():
    assert Thresholds(defaults={"wasteful": 8}).edges() == (8, 10, 20, 40)


def test_power_is_never_tiered():
    assert Thresholds().tier("POWER_W", 219.0) == ""


@pytest.mark.parametrize("written,header", [
    ("gpu", "GPU%"), ("GPU", "GPU%"), ("GPU%", "GPU%"), ("sm_act", "SM_ACT%"),
    ("cpu", "CPU%"), (" Dram ", "DRAM%"),
])
def test_metric_keys_are_written_the_way_metrics_are_talked_about(written, header):
    assert config_module.metric_header(written) == header


def test_power_has_no_yellow_band():
    t = Thresholds(floors=power_floors(100, {"RTX": 330}))
    assert {t.grade("POWER_W", w) for w in (0, 99, 135, 289, 700)} == {"red", "green"}
    assert t.grade("POWER_W", 100) == "green"
    assert floor_band(480, 330) == "green"
    assert t.grade("GPU%", 15) == "yellow"


def test_power_is_graded_in_watts_not_percent():
    t = Thresholds(floors=power_floors(100))
    assert t.grade("POWER_W", 73) == "red"
    assert t.grade("POWER_W", 289) == "green"


def test_power_floor_comes_from_the_config_file(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("[thresholds]\npower_w = 150\n")
    assert load_config(str(path)).thresholds.power_w == 150.0


def test_a_column_with_no_percent_is_ungraded():
    t = Thresholds()
    assert t.grade("RUNTIME", 5) == "" and t.grade("ENERGY_kWh", 0.3) == ""


def test_example_config_text(tmp_path):
    import pathlib

    text = example_config_text()
    generic = pathlib.Path(__file__).resolve().parents[2] / "examples" / "generic" / "scope.toml"
    assert text == generic.read_text()
    path = tmp_path / "scope.toml"
    path.write_text(text)
    assert load_config(str(path)).prometheus_url == "https://prometheus.example.org"


def test_a_config_still_setting_the_old_top_level_keys_is_refused(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("[thresholds]\ngpu = 25\nmem = 30\n")
    with pytest.raises(ScopeError) as raised:
        load_config(str(path))
    assert "[thresholds] gpu, mem no longer apply at the top level" in str(raised.value)
    assert "[thresholds.summary.<edge>]" in str(raised.value)


def test_the_flat_edge_keys_are_refused_too(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("[thresholds]\nred = 25\ncpu = 5\nwasteful = 3\naverage = 50\n")
    with pytest.raises(ScopeError,
                       match="average, cpu, red, wasteful no longer apply at the top level"):
        load_config(str(path))


def test_power_w_is_not_flagged_as_stale(tmp_path, capsys):
    path = tmp_path / "c.toml"
    path.write_text("[thresholds]\npower_w = 150\n")
    load_config(str(path))
    assert "no longer apply" not in capsys.readouterr().err


def test_the_new_section_name_applies_and_says_nothing(tmp_path, capsys):
    path = tmp_path / "c.toml"
    path.write_text("[eff.floor.power]\ndefault = 250\n")
    assert load_config(str(path)).thresholds.floor_of("POWER_W") == 250
    assert "is now" not in capsys.readouterr().err


def test_an_unknown_section_is_refused(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("[promtheus]\nurl = 'http://x'\n[defaults]\ndays = 3\n")
    with pytest.raises(ScopeError) as raised:
        load_config(str(path))
    assert str(raised.value).startswith(
        "sgpu scope reads no table [promtheus]; its tables are colors, defaults, eff, gpu,")


def test_the_shipped_config_loads_without_a_word(tmp_path, capsys):
    path = tmp_path / "c.toml"
    path.write_text(example_config_text())
    load_config(str(path), env={})
    assert capsys.readouterr().err == ""


def test_the_old_block_scoped_one_level_short_is_rejected(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("[thresholds.summary]\nwasteful = 2\n")
    with pytest.raises(ScopeError, match="must be a table of per-metric cutoffs"):
        load_config(str(path))


def test_an_unknown_edge_name_is_rejected(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("[thresholds.summary.wastefull]\ndefault = 2\n")
    with pytest.raises(ScopeError, match="has no edge wastefull"):
        load_config(str(path))


def test_a_non_numeric_cutoff_is_rejected(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('[thresholds.summary.wasteful]\ngpu = "two"\n')
    with pytest.raises(ScopeError, match="is not a number"):
        load_config(str(path))


def test_edges_that_decrease_are_rejected(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("[thresholds.summary.inefficient]\ncpu = 1\n")
    with pytest.raises(ScopeError, match=r"CPU% edges must not decrease"):
        load_config(str(path))


def test_equal_edges_are_allowed(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("[thresholds.summary.wasteful]\ndefault = 10\n")
    assert load_config(str(path)).thresholds.edges() == (10, 10, 20, 40)


@pytest.mark.parametrize("view", ["summary", "timeslice"])
def test_an_unknown_metric_key_is_refused(tmp_path, view):
    path = tmp_path / "c.toml"
    path.write_text("[thresholds.%s.wasteful]\ndefault = 2\ngpuu = 0.1\npower = 50\n" % view)
    with pytest.raises(ScopeError) as raised:
        load_config(str(path))
    assert str(raised.value).startswith(
        "[thresholds.%s.wasteful] names no percentage metric 'gpuu', 'power'." % view)


MISSPELLED = [
    ("[thresholds]\nedegs = [0.1, 10, 20, 40]\n",
     "[thresholds] does not take 'edegs'; it takes edges, power_w, power_w_by_model, summary,"
     " timeslice"),
    ("[thresholds]\npower_ww = 50\n", "[thresholds] does not take 'power_ww'"),
    ("[thresholds]\npower_w_by_modle = { \"NVIDIA A40\" = 40 }\n",
     "[thresholds] does not take 'power_w_by_modle'"),
    ("[thresholds.sumary.wasteful]\ndefault = 0.1\n", "[thresholds] does not take 'sumary'"),
    ("[thresholds.summary.wasteful]\ngpuu = 0.1\n",
     "[thresholds.summary.wasteful] names no percentage metric 'gpuu'"),
    ("[thresholds.timeslice.average]\nsm_actt = 30\n",
     "[thresholds.timeslice.average] names no percentage metric 'sm_actt'"),
    ("[thresholds]\nwasteful = 0.1\n", "[thresholds] wasteful no longer apply at the top level"),
    ('[defaults]\nverdict_windw = "60m"\n', "[defaults] does not take 'verdict_windw'; it takes"
     " days, long_running, max_running_jobs, max_time, min_elapsed, running_min_elapsed,"
     " state, timeout, verdict_window, workers, worst_jobs"),
    ('[defaults]\nmin_elapse = "0s"\n', "[defaults] does not take 'min_elapse'"),
    ("[prometheus]\nsampling_perod = 30\n", "[prometheus] does not take 'sampling_perod'; it"
     " takes credentials_file, max_queries_per_second, query_burst, sampling_period,"
     " site_prom_config_path, url"),
    ('[prometheus]\nulr = "https://typo.example.org"\n', "[prometheus] does not take 'ulr'"),
    ("[threshold]\nedges = [0.1, 10, 20, 40]\n", "sgpu scope reads no table [threshold];"),
    ("[ef]\nvote = [\"gpu\"]\n", "sgpu scope reads no table [ef];"),
    ("edges = [0.1, 10, 20, 40]\n", "sgpu scope reads no table [edges];"),
    ("[eff]\nvotes = [\"gpu\"]\n", "[eff] has no 'votes'"),
    ("[eff.ceiling]\ncpuu = \"average\"\n", "[eff.ceiling] names no metric 'CPUU%'"),
    ("[report]\nverify_window = [\"1h\"]\n", "[report] does not know 'verify_window'"),
]


@pytest.mark.parametrize("body,expect", MISSPELLED)
def test_a_misspelled_policy_key_is_refused_when_the_file_loads(tmp_path, body, expect):
    path = tmp_path / "scope.toml"
    path.write_text(body)
    with pytest.raises(ScopeError) as raised:
        load_config(str(path), env={})
    assert str(raised.value).startswith(expect), str(raised.value)


def _loaded(tmp_path, body: str, **kwargs) -> Config:
    path = tmp_path / ("%d.toml" % len(list(tmp_path.iterdir())))
    path.write_text(body)
    return load_config(str(path), env={}, **kwargs)


@pytest.mark.parametrize("body,unread", [
    ('[metrics.nvml]\nsummary = ["sm_act"]\n', "[metrics.nvml] summary"),
    ('[metrics.cgroup]\ntimeseries = ["cpu"]\n', "[metrics.cgroup] timeseries"),
])
def test_a_view_list_of_a_family_that_does_not_lead_is_named_and_not_read(tmp_path, capsys,
                                                                          body, unread):
    loaded = _loaded(tmp_path, body)
    assert capsys.readouterr().err == (
        "note: %s is not read: only [metrics.dcgm], the family that serves GPU columns first,"
        " holds view lists that apply; move it to [metrics] to use it.\n" % unread)
    assert loaded.metrics == _loaded(tmp_path, "").metrics


def test_the_view_list_of_the_leading_family_is_read_without_a_note(tmp_path, capsys):
    loaded = _loaded(tmp_path, '[metrics.dcgm]\nsummary = ["sm_act"]\n')
    assert capsys.readouterr().err == ""
    assert loaded.metrics == _loaded(tmp_path, '[metrics]\nsummary = ["sm_act"]\n').metrics


def test_a_family_view_list_that_a_top_level_list_replaces_is_named(tmp_path, capsys):
    loaded = _loaded(tmp_path, '[metrics]\nsummary = ["gpu"]\n'
                               '[metrics.dcgm]\nsummary = ["sm_act"]\n')
    assert capsys.readouterr().err == (
        "note: [metrics.dcgm] summary is not read: the [metrics] summary list wins over it.\n")
    assert loaded.metrics == _loaded(tmp_path, '[metrics]\nsummary = ["gpu"]\n').metrics


def test_the_note_follows_the_family_the_gpu_source_puts_first(tmp_path, capsys):
    _loaded(tmp_path, '[metrics.dcgm]\nsummary = ["gpu"]\n[metrics.nvml]\nsummary = ["gpu"]\n',
            gpu_source="nvml")
    assert capsys.readouterr().err == (
        "note: [metrics.dcgm] summary is not read: only [metrics.nvml], the family that serves"
        " GPU columns first, holds view lists that apply; move it to [metrics] to use it.\n")


def test_the_jobstats_summary_backed_metrics_are_known(tmp_path, capsys):
    path = tmp_path / "c.toml"
    path.write_text("[thresholds.summary.wasteful]\ncpu = 5\nmem = 3\n")
    cfg = load_config(str(path))
    assert "names no metric" not in capsys.readouterr().err
    assert cfg.thresholds.edge("wasteful", "CPU%") == 5
    assert cfg.thresholds.edge("wasteful", "MEM%") == 3


def test_the_power_floor_can_differ_per_gpu_model():
    t = Thresholds(floors=power_floors(100, {
        "NVIDIA RTX PRO 6000 Blackwell Server Edition": 330,
        "Tesla V100-PCIE-32GB": 45}))
    assert t.floor_for("NVIDIA RTX PRO 6000 Blackwell Server Edition") == 330
    assert t.floor_for("Tesla V100-PCIE-32GB") == 45


@pytest.mark.parametrize("model", ["NVIDIA H100 80GB HBM3", None, ""])
def test_an_unlisted_or_unknown_model_falls_back_to_the_global_floor(model):
    t = Thresholds(floors=power_floors(100, {"Tesla V100-PCIE-32GB": 45}))
    assert t.floor_for(model) == 100


def test_the_per_model_table_is_read_from_config(tmp_path, monkeypatch):
    path = tmp_path / "c.toml"
    path.write_text('[thresholds]\npower_w = 100\n\n'
                    '[thresholds.power_w_by_model]\n"NVIDIA A40" = 40\n')
    cfg = config_module.load_config(path=str(path))
    assert cfg.thresholds.floor_for("NVIDIA A40") == 40
    assert cfg.thresholds.floor_for("NVIDIA A100-SXM4-40GB") == 100


def test_no_per_model_table_is_not_an_error(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("[thresholds]\npower_w = 100\n")
    loaded = config_module.load_config(path=str(path))
    assert loaded.thresholds.floor_for("anything") == 100


@pytest.mark.parametrize("written", ["gpu", "GPU", "GPU%", "duty", " Gpu "])
def test_a_metric_is_nameable_by_any_of_its_forms(written, tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('[metrics]\ntimeseries = ["%s"]\n' % written)
    specs = load_config(str(path)).metrics.timeseries
    assert [s.header for s in specs] == ["GPU%"]


def test_metrics_print_in_catalog_order_not_the_order_written(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('[metrics]\ntimeseries = ["dram", "gpu", "power", "sm_act"]\n')
    specs = load_config(str(path)).metrics.timeseries
    assert [s.header for s in specs] == ["GPU%", "SM_ACT%", "DRAM%", "POWER_W"]


def test_extended_takes_all_or_a_list(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('[metrics]\nextended = "all"\n')
    assert len(load_config(str(path)).metrics.extended) == len(dcgm.catalog().all_specs)
    path.write_text('[metrics]\nextended = ["gpu", "temp"]\n')
    assert "TEMP_C" in [s.header for s in load_config(str(path)).metrics.extended]


def test_timeseries_all_selects_every_gpu_and_host_metric(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('[metrics]\ntimeseries = "all"\n')
    metrics = load_config(str(path)).metrics
    assert len(metrics.timeseries) == len(dcgm.catalog().all_specs)
    assert [s.header for s in metrics.host_timeseries] == \
        [s.header for s in cpu.default_view("extended")]
    assert [s.header for s in metrics.host_summary] == \
        [s.header for s in cpu.default_view("summary")]


def test_a_mixed_timeseries_list_selects_its_gpu_and_host_metrics(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('[metrics]\ntimeseries = ["gpu", "cpu_user"]\n')
    metrics = load_config(str(path)).metrics
    assert [s.header for s in metrics.timeseries] == ["GPU%"]
    assert [s.header for s in metrics.host_timeseries] == ["CPU_USER%"]
    assert [s.header for s in metrics.host_summary] == \
        [s.header for s in cpu.default_view("summary")]


def test_a_gpu_only_timeseries_list_keeps_the_built_in_host_series(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('[metrics]\ntimeseries = ["gpu"]\n')
    metrics = load_config(str(path)).metrics
    assert [s.header for s in metrics.host_timeseries] == \
        [s.header for s in cpu.default_view("timeseries")]


def test_an_unnamed_view_keeps_its_built_in_list(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('[metrics]\ntimeseries = ["gpu"]\n')
    cfg = load_config(str(path))
    active = dcgm.catalog()
    assert [s.header for s in cfg.metrics.summary] == [
        s.header for s in active.all_specs
        if s in active.default_specs or s in dcgm.default_view("summary")]
    assert {"TEMP_C", "TEMPmax_C"} <= {s.header for s in cfg.metrics.summary}
    assert [s.header for s in cfg.metrics.timeseries] != [s.header for s in dcgm.catalog().key_specs]


def test_the_jobstats_summary_backed_metrics_cannot_be_dropped_from_the_summary(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('[metrics]\nsummary = ["sm_act"]\n')
    cfg = load_config(str(path))
    columns = {s.column for s in cfg.metrics.summary}
    assert {"GPU%", "GMEM_GB", "GMEM_TOTAL_GB"} <= columns
    assert "SM_ACT%" in columns
    path.write_text('[metrics]\ntimeseries = ["sm_act"]\n')
    assert [s.header for s in load_config(str(path)).metrics.timeseries] == ["SM_ACT%"]


def test_an_unknown_metric_name_is_rejected_with_the_catalog(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('[metrics]\nsummary = ["gpuu"]\n')
    with pytest.raises(ScopeError, match="names no metric 'gpuu'"):
        load_config(str(path))


@pytest.mark.parametrize("body,match", [
    ('[metrics]\nsummary = "sm_act"\n', "must be a list"),
    ('[metrics]\nsummary = []\n', "is empty"),
    ('[metrics]\ndetail = ["gpu"]\n', "has no detail"),
])
def test_metrics_shape_errors(body, match, tmp_path):
    path = tmp_path / "c.toml"
    path.write_text(body)
    with pytest.raises(ScopeError, match=match):
        load_config(str(path))


def test_each_tier_gets_its_own_colour(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('[colors]\nwasteful = "bright_red"\naverage = "cyan"\n')
    palette = load_config(str(path)).palette
    assert palette.for_tier("wasteful") == "bright_red"
    assert palette.for_tier("average") == "cyan"
    assert palette.for_tier("inefficient") == "red"
    assert palette.for_tier("needs improvement") == "yellow"
    assert palette.for_tier("improvement") == "yellow"


def test_a_bucket_takes_the_colour_of_the_least_bad_tier_it_covers():
    from sgpu.scope.config import Palette
    p = Palette(colors={"wasteful": "bright_red", "good": "blue"})
    assert p.for_bucket("red") == "red"
    assert p.for_bucket("green") == "blue"


def test_the_sgr_table_resolves_every_role_a_renderer_may_ask_for():
    from sgpu.scope.config import Palette
    sgr = Palette(colors={"average": "cyan"}).sgr()
    for role in ("red", "yellow", "green", "wasteful", "needs improvement",
                 "improvement", "average", "good", "long_running"):
        assert sgr[role].startswith("\033["), role
    assert sgr["average"] == "\033[36m"


def test_256_colour_codes_are_accepted(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('[colors]\ngood = "color(33)"\n')
    palette = load_config(str(path)).palette
    assert palette.for_tier("good") == "color(33)"
    assert palette.sgr()["good"] == "\033[38;5;33m"


@pytest.mark.parametrize("index", [0, 255])
def test_a_palette_index_from_0_to_255_is_accepted(tmp_path, index):
    path = tmp_path / "c.toml"
    path.write_text('[colors]\ngood = "color(%d)"\n' % index)
    assert load_config(str(path)).palette.sgr()["good"] == "\033[38;5;%dm" % index


@pytest.mark.parametrize("index", [256, 999])
def test_a_palette_index_above_255_is_refused(tmp_path, index):
    path = tmp_path / "c.toml"
    path.write_text('[colors]\ngood = "color(%d)"\n' % index)
    with pytest.raises(ScopeError) as raised:
        load_config(str(path))
    assert str(raised.value).startswith("[colors] good = 'color(%d)' is not a color" % index)
    assert "color(N) with N from 0 to 255" in str(raised.value)


@pytest.mark.parametrize("index", [256, 999])
def test_a_palette_index_above_255_is_no_colour_and_draws_none(index):
    assert not config_module.valid_colour("color(%d)" % index)
    assert config_module.Palette(colors={"good": "color(%d)" % index}).sgr()["good"] == ""


@pytest.mark.parametrize("body,match", [
    ('[colors]\nwasteful = "puce"\n', "is not a color"),
    ('[colors]\nterrible = "red"\n', "has no terrible"),
])
def test_colour_errors(body, match, tmp_path):
    path = tmp_path / "c.toml"
    path.write_text(body)
    with pytest.raises(ScopeError, match=match):
        load_config(str(path))


def test_the_new_defaults_are_read(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('[defaults]\ndays = 7\nstate = "all"\nworst_jobs = 5\n'
                    'long_running = "90m"\n')
    dfl = load_config(str(path)).defaults
    assert (dfl.days, dfl.state, dfl.worst_jobs, dfl.long_running) == (7, "all", 5, "90m")


def test_the_state_default_is_checked_by_the_same_rule_as_the_flag(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('[defaults]\nstate = "running"\n')
    with pytest.raises(ScopeError, match="not a finished state"):
        load_config(str(path))
    path.write_text('[defaults]\nstate = "completed,failed"\n')
    assert load_config(str(path)).defaults.state == "completed,failed"


def test_worst_jobs_must_be_at_least_one(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("[defaults]\nworst_jobs = 0\n")
    with pytest.raises(ScopeError, match="at least 1"):
        load_config(str(path))


@pytest.mark.parametrize("table,key", [("prometheus", "sampling_period"),
                                       ("prometheus", "query_burst"), ("defaults", "workers"),
                                       ("defaults", "days"), ("defaults", "worst_jobs"),
                                       ("defaults", "max_running_jobs")])
@pytest.mark.parametrize("value,shown", [("true", "True"), ("1.5", "1.5"), ("30.0", "30.0"),
                                         ('"30"', "'30'")])
def test_an_integer_key_is_refused_unless_it_is_a_whole_number(tmp_path, table, key, value,
                                                               shown):
    path = tmp_path / "c.toml"
    path.write_text("[%s]\n%s = %s\n" % (table, key, value))
    with pytest.raises(ScopeError) as caught:
        load_config(str(path))
    assert str(caught.value) == "[%s] %s = %s is not a whole number" % (table, key, shown)


def test_the_shipped_example_reproduces_the_built_in_behaviour(tmp_path):
    from sgpu.scope.config import Metrics, Palette
    path = tmp_path / "example.toml"
    path.write_text(example_config_text())
    cfg = load_config(str(path))
    assert [s.header for s in cfg.metrics.summary] == \
        [s.header for s in Metrics().summary]
    assert [s.header for s in cfg.metrics.timeseries] == \
        [s.header for s in Metrics().timeseries]
    assert dict(cfg.palette.colors) == dict(Palette().colors)
    assert (cfg.defaults.days, cfg.defaults.state, cfg.defaults.worst_jobs,
            cfg.defaults.long_running) == (1, "completed", 3, "3h")
    from sgpu.scope.config import DEFAULT_BANDS
    for bands in (cfg.thresholds, cfg.timeslice_thresholds):
        for key, value in DEFAULT_BANDS.items():
            assert bands.edge(key) == value
            assert bands.edge(key, "SM_ACT%") == value
        assert bands.edge("wasteful", "CPU%") == 2


def test_site_defaults_match_what_the_code_used_to_hardcode():
    site = config_module.Site()
    assert site.host_label == "host"
    assert site.jobid_label == "jobid"
    assert site.gpu_job_join == "nvidia_gpu_jobId"
    assert site.cgroup_selector == "step='',task=''"


@pytest.mark.usefixtures("hermetic_config")
def test_site_overrides_reach_every_query(tmp_path):
    from sgpu.scope.cpu import host_query, host_query_many
    from sgpu.scope.nvml import window_query
    path = tmp_path / "c.toml"
    path.write_text('[site]\nhost_label = "instance"\njobid_label = "slurm_job"\n'
                    'gpu_job_join = "gpu_job"\ncgroup_selector = "container=\'\'"\n')
    config_module.set_config(load_config(str(path)))
    assert "slurm_job='7'" in cpu.catalog().spec_by_key["cpu"].query("7", 300, 60)
    assert "container=''" in cpu.catalog().spec_by_key["cpu"].query("7", 300, 60)
    assert "slurm_job='7'" in host_query("cgroup_cpus", "max", "7", 60)
    assert 'slurm_job=~"^(7)$"' in host_query_many("cgroup_cpus", "max", [7], 60)
    assert "gpu_job == 7" in window_query("nvidia_gpu_duty_cycle", "avg", "7", 60)


@pytest.mark.usefixtures("hermetic_config")
def test_host_of_reads_the_configured_label_and_strips_the_port(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('[site]\nhost_label = "instance"\n')
    config_module.set_config(load_config(str(path)))
    assert config_module.host_of({"instance": "node07:9100"}) == "node07"
    assert config_module.host_of({"host": "node07:9100"}) == "?"


@pytest.mark.usefixtures("hermetic_config")
def test_host_of_defaults_to_host_with_no_config():
    assert config_module.host_of({"host": "node01:9400"}) == "node01"


@pytest.mark.usefixtures("hermetic_config")
def test_an_unknown_site_key_is_rejected(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('[site]\nhost_lable = "instance"\n')
    with pytest.raises(ScopeError) as exc:
        load_config(str(path))
    assert "host_lable" in str(exc.value) and "host_label" in str(exc.value)


@pytest.mark.usefixtures("hermetic_config")
@pytest.mark.parametrize("value", ['""', '"   "', "42", "true"])
def test_a_site_value_must_be_a_non_empty_string(tmp_path, value):
    path = tmp_path / "c.toml"
    path.write_text("[site]\nhost_label = %s\n" % value)
    with pytest.raises(ScopeError):
        load_config(str(path))


@pytest.mark.usefixtures("hermetic_config")
@pytest.mark.parametrize("line, label", [("", "slurm_cluster"),
                                         ('cluster_label = "cluster"', "cluster"),
                                         ('cluster_label = ""', "")])
def test_the_cluster_label_defaults_to_slurm_cluster_and_may_be_empty(tmp_path, line, label):
    path = tmp_path / "c.toml"
    path.write_text("[site]\n%s\n" % line)
    assert load_config(str(path)).site.cluster_label == label


@pytest.mark.usefixtures("hermetic_config")
@pytest.mark.parametrize("value", ["slurm-cluster", "slurm_cluster='a'", "1st", "a b"])
def test_a_cluster_label_must_be_a_label_name(tmp_path, value):
    path = tmp_path / "c.toml"
    path.write_text('[site]\ncluster_label = "%s"\n' % value)
    with pytest.raises(ScopeError, match="cluster_label = .* is not a label name"):
        load_config(str(path))


def _define(tmp_path, body):
    path = tmp_path / "m.toml"
    path.write_text(body)
    config_module.set_config(load_config(str(path)))
    return config_module.get_config()


@pytest.mark.usefixtures("hermetic_config")
@pytest.mark.parametrize("body,said", [
    ('[metrics.dcgm.gpu]\nquery = "DCGM_FI_DEV_GPU_UTIL"\n',
     "[metrics.dcgm.gpu] and the built-in GPU% both answer to the name 'gpu'. To change how "
     "GPU% is read, write [metrics.dcgm.duty_dcgm] instead"),
    ('[gpu]\nsource = "nvml"\n[metrics.dcgm.gpu]\nquery = "Q"\n',
     "write [metrics.nvml.duty] instead"),
    ('[metrics.dcgm.x]\nquery = "Q"\nheader = "SMACT"\n',
     "the built-in SM_ACT% and [metrics.dcgm.x] both answer to the name 'smact'"),
    ('[metrics.dcgm.foo]\nquery = "Q1"\n[metrics.nvml.foo]\nquery = "Q2"\n',
     "[metrics.dcgm.foo] and [metrics.nvml.foo] both answer to the name 'foo'. Give one of them"),
])
def test_a_metric_that_takes_the_name_of_another_is_refused(tmp_path, body, said):
    with pytest.raises(ScopeError) as raised:
        _define(tmp_path, body)
    assert said in str(raised.value)
    assert dcgm.catalog().metrics == tuple(dcgm.METRICS)


@pytest.mark.usefixtures("hermetic_config")
def test_a_site_can_name_a_series_and_get_it_in_the_extended_view(tmp_path):
    from sgpu.scope import dcgm, metrics
    cfg = _define(tmp_path, '[metrics.dcgm.gpu_util]\n'
                            'query = "DCGM_FI_DEV_GPU_UTIL"\n'
                            'header = "GPU_UTIL%"\ndecimals = 0\n')
    spec = dcgm.spec_named("gpu_util")
    assert spec is not None and spec.metric == "DCGM_FI_DEV_GPU_UTIL"
    assert spec.header == "GPU_UTIL%" and spec.decimals == 0
    assert spec in dcgm.catalog().all_specs
    assert "GPU_UTIL%" in [s.header for s in cfg.metrics.extended]
    assert metrics.spec_for("GPU_UTIL%") is not None
    assert "GPU_UTIL%" in config_module._known_percent_headers()


@pytest.mark.usefixtures("hermetic_config")
def test_a_site_metric_never_joins_the_default_view(tmp_path):
    from sgpu.scope import dcgm
    cfg = _define(tmp_path, '[metrics.dcgm.gpu_util]\nquery = "DCGM_FI_DEV_GPU_UTIL"\n')
    assert dcgm.spec_named("gpu_util") not in dcgm.catalog().default_specs
    assert "GPU_UTIL" not in [s.header for s in cfg.metrics.summary]
    assert dcgm.spec_named("gpu_util") not in dcgm.catalog().key_specs


@pytest.mark.usefixtures("hermetic_config")
def test_the_header_defaults_to_the_uppercased_name(tmp_path):
    from sgpu.scope import dcgm
    _define(tmp_path, '[metrics.dcgm.xid]\nquery = "DCGM_FI_DEV_XID_ERRORS"\n')
    assert dcgm.spec_named("xid").header == "XID"


@pytest.mark.usefixtures("hermetic_config")
def test_nvml_and_dcgm_families_pick_the_right_uuid_label(tmp_path):
    from sgpu.scope import dcgm
    _define(tmp_path, '[metrics.dcgm.a]\nquery = "A"\n[metrics.nvml.b]\nquery = "B"\n')
    assert dcgm.spec_named("a").uuid_label == "UUID"
    assert dcgm.spec_named("b").uuid_label == "uuid"


@pytest.mark.usefixtures("hermetic_config")
def test_a_cgroup_definition_takes_denom_and_kind(tmp_path):
    from sgpu.scope import cpu
    _define(tmp_path, '[metrics.cgroup.swap]\nquery = "cgroup_memsw_used_bytes"\n'
                      'header = "SWAP%"\ndenom = "total_memory"\nkind = "gauge"\n')
    spec = cpu.spec_named("swap")
    assert spec.metric == "cgroup_memsw_used_bytes" and spec.denom == "total_memory"
    assert "cgroup_memsw_used_bytes" in spec.query("7", 300, 60)


@pytest.mark.usefixtures("hermetic_config")
def test_a_definition_overrides_a_builtin_of_the_same_name(tmp_path):
    from sgpu.scope import cpu
    _define(tmp_path, '[metrics.cgroup.cpu]\n'
                      'query = "container_cpu_usage_seconds_total"\n'
                      'denom = "cpus"\nkind = "rate"\n')
    assert cpu.spec_named("cpu").metric == "container_cpu_usage_seconds_total"
    assert "container_cpu_usage_seconds_total" in \
        cpu.catalog().default_specs[0].query("7", 300, 60)


@pytest.mark.usefixtures("hermetic_config")
def test_registration_replaces_rather_than_accumulates(tmp_path):
    from sgpu.scope import dcgm
    before = len(dcgm.catalog().metrics)
    _define(tmp_path, '[metrics.dcgm.gpu_util]\nquery = "DCGM_FI_DEV_GPU_UTIL"\n')
    assert len(dcgm.catalog().metrics) == before + 1
    _define(tmp_path, '[metrics.dcgm.gpu_util]\nquery = "DCGM_FI_DEV_GPU_UTIL"\n')
    assert len(dcgm.catalog().metrics) == before + 1
    _define(tmp_path, "[defaults]\ndays = 1\n")
    assert len(dcgm.catalog().metrics) == before and dcgm.spec_named("gpu_util") is None


@pytest.mark.usefixtures("hermetic_config")
def test_a_definition_needs_a_query(tmp_path):
    with pytest.raises(ScopeError) as exc:
        _define(tmp_path, '[metrics.dcgm.xid]\nheader = "XID"\n')
    assert "query" in str(exc.value)


@pytest.mark.usefixtures("hermetic_config")
@pytest.mark.parametrize("body,bad", [
    ('[metrics.dcgm.x]\nquery = "A"\nreducer = "median"\n', "reducer"),
    ('[metrics.dcgm.x]\nquery = "A"\nagg = "total"\n', "agg"),
    ('[metrics.dcgm.x]\nquery = "A"\nscale = "big"\n', "scale"),
    ('[metrics.dcgm.x]\nquery = "A"\nscale = nan\n', "scale"),
    ('[metrics.dcgm.x]\nquery = "A"\nscale = inf\n', "scale"),
    ('[metrics.dcgm.x]\nquery = "A"\nscale = -inf\n', "scale"),
    ('[metrics.dcgm.x]\nquery = "A"\ndecimals = 1.5\n', "decimals"),
    ('[metrics.cgroup.x]\nquery = "A"\nkind = "counter"\n', "kind"),
    ('[metrics.cgroup.x]\nquery = "A"\ndenom = "bytes"\n', "denom"),
    ('[metrics.cgroup.x]\nquery = "A"\nscale = 100\n', "scale"),
    ('[metrics.dcgm.x]\nquery = "A"\ndenom = "cpus"\n', "denom"),
])
def test_a_bad_definition_names_the_key(tmp_path, body, bad):
    with pytest.raises(ScopeError) as exc:
        _define(tmp_path, body)
    assert bad in str(exc.value)


@pytest.mark.usefixtures("hermetic_config")
def test_an_unknown_family_is_rejected(tmp_path):
    with pytest.raises(ScopeError) as exc:
        _define(tmp_path, '[metrics.rocm.busy]\nquery = "A"\n')
    assert "rocm" in str(exc.value) and "dcgm" in str(exc.value)


@pytest.mark.usefixtures("hermetic_config")
def test_view_selections_and_definitions_coexist(tmp_path):
    cfg = _define(tmp_path, '[metrics]\nextended = "all"\n'
                            '[metrics.dcgm.gpu_util]\nquery = "DCGM_FI_DEV_GPU_UTIL"\n')
    assert "GPU_UTIL" in [s.header for s in cfg.metrics.extended]


@pytest.mark.usefixtures("hermetic_config")
def test_a_view_can_name_a_site_metric(tmp_path):
    cfg = _define(tmp_path, '[metrics]\nextended = ["sm_act", "gpu_util"]\n'
                            '[metrics.dcgm.gpu_util]\nquery = "DCGM_FI_DEV_GPU_UTIL"\n')
    headers = [s.header for s in cfg.metrics.extended]
    assert "SM_ACT%" in headers and "GPU_UTIL" in headers


@pytest.mark.usefixtures("hermetic_config")
def test_an_override_changes_only_what_it_names(tmp_path):
    from sgpu.scope import cpu, metrics
    _define(tmp_path, '[metrics.cgroup.cpu]\n'
                      'query = "container_cpu_usage_seconds_total"\n')
    spec = cpu.spec_named("cpu")
    assert spec.metric == "container_cpu_usage_seconds_total"
    assert spec.header == "CPU%"
    assert spec.decimals == 0
    assert spec.kind == "rate"
    assert spec.denom == "cpus"
    assert spec.group == "default" and "worst" in spec.roles
    assert "CPU%" in metrics.headers_with_role(metrics.WORST)


@pytest.mark.usefixtures("hermetic_config")
def test_overriding_a_gpu_builtin_keeps_its_purpose(tmp_path):
    from sgpu.scope import dcgm, metrics
    _define(tmp_path, '[metrics.nvml.duty]\nquery = "gpu_busy_percent"\n')
    spec = dcgm.spec_named("duty")
    assert spec.metric == "gpu_busy_percent" and spec.header == "GPU%"
    assert spec.group == "default" and "worst" in spec.roles
    assert "GPU%" in metrics.headers_with_role(metrics.WORST)


@pytest.mark.usefixtures("hermetic_config")
def test_vote_narrows_the_ballot(tmp_path):
    from sgpu.scope import report
    cfg = _define(tmp_path, '[eff]\nvote = ["gpu", "sm_act"]\n')
    t = cfg.thresholds
    assert t.vote == ("GPU%", "SM_ACT%")
    assert report.classify_metrics(["GPU%", "SM_ACT%", "ENC%", "CPU%"], t) == \
        ["GPU%", "SM_ACT%"]


@pytest.mark.usefixtures("hermetic_config")
def test_no_vote_key_derives_the_ballot(tmp_path):
    from sgpu.scope import report
    cfg = _define(tmp_path, "[defaults]\ndays = 1\n")
    assert cfg.thresholds.vote is None
    assert report.classify_metrics(["GPU%", "GMEM%", "CPU%"], cfg.thresholds) == \
        ["GPU%", "CPU%"]


@pytest.mark.usefixtures("hermetic_config")
def test_a_floor_table_sets_a_per_model_value(tmp_path):
    cfg = _define(tmp_path, '[eff.floor.power]\ndefault = 100\n'
                            '"NVIDIA H100 80GB HBM3" = 130\n')
    t = cfg.thresholds
    assert t.floor_of("POWER_W") == 100
    assert t.floor_of("POWER_W", "NVIDIA H100 80GB HBM3") == 130
    assert t.floor_of("POWER_W", "NVIDIA A40") == 100


@pytest.mark.usefixtures("hermetic_config")
def test_an_empty_floor_table_means_no_cap(tmp_path):
    from sgpu.scope import job_eff
    cfg = _define(tmp_path, "[eff.floor]\n")
    assert cfg.thresholds.floors == {}
    assert job_eff.classify({"GPU%": 48.0}, cfg.thresholds,
                            {"POWER_W": 80.0}, columns=["GPU%"]) == "good"


@pytest.mark.usefixtures("hermetic_config")
def test_the_old_power_w_spelling_still_caps(tmp_path):
    cfg = _define(tmp_path, "[thresholds]\npower_w = 130\n")
    assert cfg.thresholds.floor_of("POWER_W") == 130


@pytest.mark.usefixtures("hermetic_config")
def test_a_ceiling_caps_how_high_a_metric_may_vote(tmp_path):
    cfg = _define(tmp_path, '[eff.ceiling]\ncpu = "average"\n')
    assert cfg.thresholds.vote_ceiling("CPU%") == "average"
    assert cfg.thresholds.vote_ceiling("GPU%") is None


@pytest.mark.usefixtures("hermetic_config")
def test_gpu_is_checked_against_sm_activity_unless_told_otherwise(tmp_path):
    assert _define(tmp_path, "").thresholds.corroborate == {"GPU%": ("SM_ACT%", 0.1)}
    cfg = _define(tmp_path, "[eff.corroborate]\ngpu = { sm_act = 0.5 }\n")
    assert cfg.thresholds.corroborate == {"GPU%": ("SM_ACT%", 0.5)}
    assert _define(tmp_path, "[eff.corroborate]\n").thresholds.corroborate == {}, \
        "a bare table checks nothing"


@pytest.mark.usefixtures("hermetic_config")
@pytest.mark.parametrize("body,expect", [
    ('[eff]\ncorroborate = "sm_act"\n', "must be a table"),
    ("[eff.corroborate]\ngpu = 0.1\n", "ONE metric"),
    ("[eff.corroborate]\ngpu = { sm_act = 0.1, tensor = 0.1 }\n", "ONE metric"),
    ('[eff.corroborate]\ngpu = { sm_act = "low" }\n', "is not a number"),
    ("[eff.corroborate]\ngpu = { sm_akt = 0.1 }\n", "SM_AKT%"),
])
def test_a_bad_corroborate_entry_is_refused(tmp_path, body, expect):
    with pytest.raises(ScopeError) as exc:
        _define(tmp_path, body)
    assert expect in str(exc.value)


@pytest.mark.usefixtures("hermetic_config")
def test_a_metric_cannot_both_vote_and_floor(tmp_path):
    with pytest.raises(ScopeError) as exc:
        _define(tmp_path, '[eff]\nvote = ["gpu", "power"]\n'
                          '[eff.floor.power]\ndefault = 100\n')
    assert "both a vote and a floor" in str(exc.value)


@pytest.mark.usefixtures("hermetic_config")
@pytest.mark.parametrize("vote,named", [
    ('["power"]', "'power' (POWER_W)"),
    ('["gpu", "temp"]', "'temp' (TEMP_C)"),
    ('["pwrmax", "cpu"]', "'pwrmax' (PWRmax_W)"),
])
def test_a_vote_on_a_metric_the_tiers_do_not_grade_is_refused(tmp_path, vote, named):
    with pytest.raises(ScopeError) as raised:
        _define(tmp_path, "[eff]\nvote = %s\n[eff.floor]\n" % vote)
    said = str(raised.value)
    assert "[eff] vote names %s, which the tiers do not grade" % named in said
    assert "A vote takes a percentage metric: " in said
    assert "GPU%" in said and "SM_ACT%" in said


@pytest.mark.usefixtures("hermetic_config")
@pytest.mark.parametrize("shipped", ["built-in", "generic", "kempner-fas"])
def test_every_vote_of_a_shipped_example_is_graded(tmp_path, shipped):
    path = pathlib.Path(__file__).resolve().parents[2] / "examples" / shipped / "scope.toml"
    if shipped == "built-in":
        path = tmp_path / "scope.toml"
        path.write_text(example_config_text())
    thresholds = load_config(str(path)).thresholds
    assert thresholds.vote
    assert all(thresholds.tier(header, 50.0) for header in thresholds.vote)


@pytest.mark.usefixtures("hermetic_config")
def test_an_empty_vote_list_is_rejected(tmp_path):
    with pytest.raises(ScopeError) as exc:
        _define(tmp_path, "[eff]\nvote = []\n")
    assert "nothing to judge" in str(exc.value)


@pytest.mark.usefixtures("hermetic_config")
def test_a_vote_typo_is_rejected_not_ignored(tmp_path):
    with pytest.raises(ScopeError) as exc:
        _define(tmp_path, '[eff]\nvote = ["gpu", "sm_akt"]\n')
    assert "SM_AKT%" in str(exc.value)


@pytest.mark.parametrize("table,key,where", [
    ("eff", "vote", "[eff] vote"),
    ("plot", "metrics", "[plot] metrics"),
    ("metrics", "summary", "[metrics] summary"),
    ("metrics", "timeseries", "[metrics] timeseries"),
    ("metrics", "extended", "[metrics] extended"),
    ("metrics.dcgm", "summary", "[metrics] summary"),
    ("metrics.dcgm", "timeseries", "[metrics] timeseries"),
    ("metrics.dcgm", "extended", "[metrics] extended"),
])
@pytest.mark.parametrize("value", [
    "{ gpu = false }",
    "{ gpu = true, sm_act = false }",
    "{ gpu = { sm_act = 1 } }",
    "[{ gpu = false }]",
    '["gpu", { sm_act = { at = 1 } }]',
    "true",
    "[true]",
])
def test_a_metric_list_written_as_anything_but_quoted_names_is_refused(tmp_path, table, key,
                                                                       where, value):
    with pytest.raises(ScopeError) as raised:
        _define(tmp_path, "[%s]\n%s = %s\n" % (table, key, value))
    assert where in str(raised.value)


def test_a_vote_table_is_refused_rather_than_read_as_its_keys(tmp_path):
    with pytest.raises(ScopeError) as raised:
        _define(tmp_path, "[eff]\nvote = { gpu = false }\n")
    assert str(raised.value) == (
        "[eff] vote must be a list of metric names, such as [\"gpu\", \"sm_act\"], "
        "not {'gpu': False}")


@pytest.mark.usefixtures("hermetic_config")
def test_a_floor_without_a_default_is_rejected(tmp_path):
    with pytest.raises(ScopeError) as exc:
        _define(tmp_path, '[eff.floor.power]\n"NVIDIA A40" = 40\n')
    assert "needs a `default`" in str(exc.value)


@pytest.mark.usefixtures("hermetic_config")
def test_a_ceiling_must_name_a_tier(tmp_path):
    with pytest.raises(ScopeError) as exc:
        _define(tmp_path, '[eff.ceiling]\ncpu = "meh"\n')
    assert "is not a tier" in str(exc.value)


@pytest.mark.usefixtures("hermetic_config")
def test_an_unknown_eff_key_is_rejected(tmp_path):
    with pytest.raises(ScopeError) as exc:
        _define(tmp_path, '[eff]\nvotes = ["gpu"]\n')
    assert "votes" in str(exc.value) and "vote, floor, ceiling" in str(exc.value)


@pytest.mark.parametrize("key,header", [
    ("gpu", "GPU%"), ("GPU", "GPU%"), ("GPU%", "GPU%"),
    ("sm_act", "SM_ACT%"), ("cpu", "CPU%"),
    ("power", "POWER_W"), ("energy", "ENERGY_kWh"),
    ("dcgm-sm_act", "SM_ACT%"), ("cgroup-cpu", "CPU%"), ("nvml-gpu", "GPU%"),
])
def test_metric_header_resolves_through_the_catalog(key, header):
    assert config_module.metric_header(key) == header


def test_mem_means_host_memory_not_gpu_memory():
    assert config_module.metric_header("mem") == "MEM%"
    assert config_module.metric_header("gmem") == "GMEM%"


def test_an_unknown_name_still_falls_through_to_the_guess():
    assert config_module.metric_header("gpuu") == "GPUU%"


@pytest.mark.usefixtures("hermetic_config")
def test_report_and_plot_default_to_the_built_ins(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("")
    cfg = load_config(str(path))
    assert cfg.report.sections == config_module.REPORT_SECTIONS
    assert cfg.plot.metrics == config_module.DEFAULT_PLOT_METRICS
    assert cfg.plot.max_rows == config_module.DEFAULT_HEAT_MAX_ROWS


@pytest.mark.usefixtures("hermetic_config")
def test_report_sections_reorder_and_drop(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('[report]\nsections = ["problems", "metrics"]\n')
    assert load_config(str(path)).report.sections == ("problems", "metrics")


@pytest.mark.usefixtures("hermetic_config")
@pytest.mark.parametrize("body,expect", [
    ('sections = ["nonsense"]', "has no 'nonsense'"),
    ('sections = "metrics"', "must be a list"),
    ('sections = ["metrics", "metrics"]', "repeats metrics"),
    ('order = ["metrics"]', "does not know 'order'"),
])
def test_report_rejects_a_bad_sections_list(tmp_path, body, expect):
    path = tmp_path / "c.toml"
    path.write_text("[report]\n%s\n" % body)
    with pytest.raises(ScopeError) as excinfo:
        load_config(str(path))
    assert expect in str(excinfo.value)


@pytest.mark.usefixtures("hermetic_config")
def test_plot_metrics_take_short_names_or_headers(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('[plot]\nmetrics = ["sm_act", "DUTY%", "power"]\n')
    assert load_config(str(path)).plot.metrics == ("SM_ACT%", "DUTY%", "POWER_W")


@pytest.mark.usefixtures("hermetic_config")
@pytest.mark.parametrize("body,expect", [
    ('palette = [196, 999]', "256-color codes"),
    ('palette = ["red"]', "256-color codes"),
    ('metrics = []', "omit the key"),
    ('metrics = "gpu"', "must be a list"),
    ('metrics = ["gpu", 1]', "[plot] metrics must list each metric as a quoted name, not 1"),
    ('metrics = ["gpu", " "]', "[plot] metrics must list each metric as a quoted name, not ' '"),
    ('max_rows = 0', "positive integer"),
    ('panels = -1', "positive integer"),
    ('colours = [1]', "does not know 'colours'"),
])
def test_plot_rejects_bad_values(tmp_path, body, expect):
    path = tmp_path / "c.toml"
    path.write_text("[plot]\n%s\n" % body)
    with pytest.raises(ScopeError) as excinfo:
        load_config(str(path))
    assert expect in str(excinfo.value)


def _edges_config(tmp_path, body):
    path = tmp_path / "c.toml"
    path.write_text(body)
    return load_config(str(path))


@pytest.mark.usefixtures("hermetic_config")
def test_edges_seeds_both_views(tmp_path):
    cfg = _edges_config(tmp_path, "[thresholds]\nedges = [5, 15, 25, 50]\n")
    for bands in (cfg.thresholds, cfg.timeslice_thresholds):
        assert [bands.edge(k) for k in config_module.EDGE_KEYS] == [5, 15, 25, 50]


@pytest.mark.usefixtures("hermetic_config")
def test_a_per_view_table_overrides_edges(tmp_path):
    cfg = _edges_config(tmp_path, "[thresholds]\nedges = [5, 15, 25, 50]\n"
                                  "[thresholds.summary.wasteful]\ncpu = 9\n")
    assert cfg.thresholds.edge("wasteful", "CPU%") == 9
    assert cfg.thresholds.edge("wasteful", "GPU%") == 5
    assert cfg.thresholds.edge("average", "CPU%") == 50
    assert cfg.timeslice_thresholds.edge("wasteful", "CPU%") == 5


@pytest.mark.usefixtures("hermetic_config")
def test_edges_matching_the_builtins_keeps_the_calibrations(tmp_path):
    cfg = _edges_config(tmp_path, "[thresholds]\nedges = [2, 10, 20, 40]\n")
    assert cfg.thresholds.edge("wasteful", "CPU%") == 2


def test_default_config_puts_cpu_on_the_common_wasteful_edge(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("")
    cfg = load_config(str(path))
    for bands in (cfg.thresholds, cfg.timeslice_thresholds):
        assert bands.tier("CPU%", 3) == "inefficient"
        assert bands.tier("CPU%", 1.9) == "wasteful"


def test_a_site_keeps_the_cpu_edge_5_through_the_wasteful_tables(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("[thresholds.summary.wasteful]\ncpu = 5\n"
                    "[thresholds.timeslice.wasteful]\ncpu = 5\n")
    cfg = load_config(str(path))
    for bands in (cfg.thresholds, cfg.timeslice_thresholds):
        assert bands.edge("wasteful", "CPU%") == 5
        assert bands.tier("CPU%", 3) == "wasteful"


@pytest.mark.usefixtures("hermetic_config")
def test_retuned_edges_drop_the_calibrations(tmp_path):
    cfg = _edges_config(tmp_path, "[thresholds]\nedges = [3, 10, 20, 40]\n")
    assert cfg.thresholds.edge("wasteful", "CPU%") == 3
    assert cfg.thresholds.edge("average", "CPU%") == 40


@pytest.mark.usefixtures("hermetic_config")
@pytest.mark.parametrize("body,expect", [
    ("edges = [40, 10, 20, 2]", "must not decrease"),
    ("edges = [1, 2, 3]", "takes 4 numbers"),
    ("edges = 2", "must be a list of 4 numbers"),
    ('edges = "2,10,20,40"', "must be a list of 4 numbers"),
    ('edges = ["a", 2, 3, 4]', "is not a number"),
])
def test_edges_rejects_a_bad_ladder(tmp_path, body, expect):
    with pytest.raises(ScopeError) as excinfo:
        _edges_config(tmp_path, "[thresholds]\n%s\n" % body)
    assert expect in str(excinfo.value)


H100 = "NVIDIA H100 80GB HBM3"


@pytest.mark.usefixtures("hermetic_config")
@pytest.mark.parametrize("value", ["inf", "-inf", "nan"])
@pytest.mark.parametrize("body,where", [
    ("[thresholds]\nedges = [{v}, 10, 20, 40]\n", "[thresholds] edges: wasteful"),
    ("[thresholds.timeslice.wasteful]\ndefault = {v}\n",
     "[thresholds.timeslice.wasteful]: default"),
    ("[thresholds.summary.inefficient]\ngpu = {v}\n", "[thresholds.summary.inefficient]: gpu"),
    ("[eff.floor.power]\ndefault = {v}\n", "[eff.floor.power]: default"),
    ('[eff.floor.power]\ndefault = 100\n"%s" = {v}\n' % H100, "[eff.floor.power]: %s" % H100),
    ("[thresholds]\npower_w = {v}\n", "[thresholds] power_w"),
    ('[thresholds.power_w_by_model]\n"%s" = {v}\n' % H100,
     "[thresholds] power_w_by_model: %s" % H100),
    ("[eff.corroborate]\ngpu = {{ sm_act = {v} }}\n", "[eff.corroborate] gpu: sm_act"),
])
def test_a_cutoff_that_is_not_finite_is_refused(tmp_path, body, where, value):
    with pytest.raises(ScopeError) as excinfo:
        _edges_config(tmp_path, body.format(v=value))
    assert "%s = %s is not a finite number" % (where, value) in str(excinfo.value)


@pytest.mark.usefixtures("hermetic_config")
def test_the_one_view_note_names_edges_when_they_are_set(tmp_path, capsys):
    _edges_config(tmp_path, "[thresholds]\nedges = [5, 15, 25, 50]\n"
                            "[thresholds.summary.wasteful]\ndefault = 6\n")
    assert "keeps the [thresholds] edges" in capsys.readouterr().err

    _edges_config(tmp_path, "[thresholds.summary.wasteful]\ndefault = 6\n")
    assert "keeps the built-in edges" in capsys.readouterr().err


@pytest.mark.usefixtures("hermetic_config")
def test_endpoint_source_names_which_of_the_three_answered(tmp_path,
                                                           monkeypatch):
    from sgpu.scope.config import endpoint_source

    path = tmp_path / "c.toml"
    path.write_text('[prometheus]\nurl = "http://from-file:9090"\n')
    cfg = load_config(str(path))
    assert cfg.prometheus_url == "http://from-file:9090"
    assert endpoint_source(cfg) == "[prometheus] url"

    monkeypatch.setenv("SGPU_SCOPE_PROM_URL", "http://from-env:9090")
    cfg = load_config(str(path))
    assert cfg.prometheus_url == "http://from-env:9090"
    assert endpoint_source(cfg) == "$SGPU_SCOPE_PROM_URL"


def test_endpoint_source_marks_an_auto_discovered_jobstats_config(monkeypatch, tmp_path):
    from sgpu.scope.config import endpoint_source

    site = tmp_path / "bin"
    site.mkdir()
    (site / "config.py").write_text('PROM_SERVER = "http://site:9090"\n')
    monkeypatch.setattr(config_module, "_discover_site_jobstats_dir", lambda: str(site))
    assert "auto-discovered" in endpoint_source(_cfg())

    explicit = endpoint_source(_cfg(site_prom_config_path=str(site)))
    assert "config.py (jobstats)" in explicit and "auto-discovered" not in explicit


def test_endpoint_source_is_empty_rather_than_raising_when_unresolved(monkeypatch):
    from sgpu.scope.config import endpoint_source

    monkeypatch.setattr(config_module, "_discover_site_jobstats_dir", lambda: None)
    assert endpoint_source(_cfg()) == ""


def _store(table):
    return config_module._store(table)


def test_the_store_section_has_defaults_for_everything():
    got = _store({})
    assert got.path == ()
    assert got.nolock is None and got.timeout > 0


@pytest.mark.parametrize("value", [True, False])
def test_a_boolean_nolock_is_kept(value):
    assert _store({"nolock": value}).nolock is value


@pytest.mark.parametrize("value", ["false", "true", "", 0, 1, 0.0])
def test_a_nolock_that_is_not_a_boolean_is_refused(value):
    with pytest.raises(ScopeError) as caught:
        _store({"nolock": value})
    assert str(caught.value) == "[store] nolock must be true or false, not %r" % (value,)


def test_a_quoted_false_in_the_file_does_not_turn_locking_off(tmp_path):
    path = tmp_path / "scope.toml"
    path.write_text('[store]\nnolock = "false"\n')
    with pytest.raises(ScopeError, match="nolock must be true or false, not 'false'"):
        load_config(path=str(path), env={})


def test_one_path_may_be_written_as_a_bare_string():
    assert _store({"path": "/n/site/series.sqlite3"}).path == ("/n/site/series.sqlite3",)


def test_the_read_order_is_kept_as_written():
    got = _store({"path": ["b.sqlite3", "a.sqlite3", "c.sqlite3"]})
    assert got.path == ("b.sqlite3", "a.sqlite3", "c.sqlite3")


def test_a_collector_setting_written_here_is_refused_and_redirected():
    with pytest.raises(ScopeError) as exc:
        _store({"partitions": ["kempner_*"]})
    assert "store.toml" in str(exc.value)


def test_a_location_defaults_to_read_and_write():
    got = _store({"path": "/n/site/store"})
    assert [(ln.path, ln.access) for ln in got.location] == [("/n/site/store", "read-write")]
    assert got.location[0].readable and got.location[0].writable


def test_a_read_only_copy_is_read_but_never_written():
    got = _store({"location": [
        {"path": "/n/lustre/store", "access": "read-write"},
        {"path": "/n/nfs/backup", "access": "read"},
    ]})
    primary, replica = got.location
    assert (primary.readable, primary.writable) == (True, True)
    assert (replica.readable, replica.writable) == (True, False)
    assert got.path == ("/n/lustre/store", "/n/nfs/backup")


def test_a_write_only_location_is_never_read():
    got = _store({"location": [{"path": "/n/only/written", "access": "write"}]})
    assert got.path == ()
    assert got.location[0].writable and not got.location[0].readable


def test_the_location_order_is_kept_as_written():
    got = _store({"location": [{"path": "/b"}, {"path": "/a"}, {"path": "/c"}]})
    assert got.path == ("/b", "/a", "/c")


def test_both_spellings_at_once_are_refused():
    with pytest.raises(ScopeError) as exc:
        _store({"path": "/a", "location": [{"path": "/b"}]})
    assert "path" in str(exc.value) and "location" in str(exc.value)


@pytest.mark.parametrize("bad,says", [
    ({"location": [{"path": "/a", "access": "readwrite"}]}, "read-write"),
    ({"location": [{"path": "/a", "access": "rw"}]}, "read-write"),
    ({"location": [{"access": "read"}]}, "no path"),
    ({"location": [{"path": "/a", "mode": "read"}]}, "access, path"),
    ({"location": "/a"}, "list of tables"),
])
def test_a_malformed_location_says_what_was_expected(bad, says):
    with pytest.raises(ScopeError) as exc:
        _store(bad)
    assert says in str(exc.value)


@pytest.mark.parametrize("bad,says", [
    ({"path": ["/a.sqlite3", 3]}, "[store] path must list each path as a quoted string, not 3"),
    ({"path": ["/a.sqlite3", True]},
     "[store] path must list each path as a quoted string, not True"),
    ({"path": ["/a.sqlite3", ""]}, "an empty path in [store] path names no file; remove it"),
    ({"path": [" "]}, "an empty path in [store] path names no file; remove it"),
    ({"path": False}, "[store] path must be a path or a list of paths, not False"),
    ({"path": 0}, "[store] path must be a path or a list of paths, not 0"),
    ({"location": [{"path": 5}]}, "[store] location entry 1 path must be a quoted string, not 5"),
    ({"location": [{"path": "/a"}, {"path": ["/b"]}]},
     "[store] location entry 2 path must be a quoted string, not ['/b']"),
])
def test_a_store_path_that_is_not_a_string_is_refused(bad, says):
    with pytest.raises(ScopeError) as exc:
        _store(bad)
    assert str(exc.value) == says


@pytest.mark.parametrize("table", [{"path": ""}, {"path": "  "}, {"path": []}, {"location": []}])
def test_an_empty_store_path_still_means_no_archive(table):
    assert _store(table).path == ()


def test_a_number_in_the_store_path_list_stops_the_load(tmp_path):
    path = tmp_path / "scope.toml"
    path.write_text('[store]\npath = ["/n/site/series.sqlite3", 3]\n')
    with pytest.raises(ScopeError, match="must list each path as a quoted string, not 3"):
        load_config(path=str(path), env={})


@pytest.mark.parametrize("key,written,value", [
    ("min_elapsed", "30", 30),
    ("running_min_elapsed", "false", False),
    ("long_running", "0", 0),
    ("long_running", '["3h"]', ["3h"]),
])
def test_a_default_duration_that_is_not_a_string_is_refused(tmp_path, key, written, value):
    path = tmp_path / "scope.toml"
    path.write_text("[defaults]\n%s = %s\n" % (key, written))
    with pytest.raises(ScopeError) as caught:
        load_config(path=str(path), env={})
    assert str(caught.value) == '[defaults] %s must be a duration such as "30m", not %r' % (
        key, value)


def test_an_empty_running_floor_still_means_the_finished_one(tmp_path):
    path = tmp_path / "scope.toml"
    path.write_text('[defaults]\nmin_elapsed = "45m"\nrunning_min_elapsed = ""\n')
    defaults = load_config(path=str(path), env={}).defaults
    assert defaults.min_elapsed_for("running") == ("45m", "min_elapsed")


def test_the_store_is_a_section_scope_knows_about():
    assert "store" in config_module.KNOWN_SECTIONS


def test_the_store_section_reaches_the_resolved_config():
    assert config_module.load_config().store.timeout > 0


def _checkout(tmp_path):
    (tmp_path / "src" / "sgpu" / "scope").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text("")
    return tmp_path


def test_configfiles_comes_before_the_repo_root(monkeypatch, tmp_path):
    from sgpu.scope import config as sc

    root = _checkout(tmp_path)
    monkeypatch.setattr(sc, "_repo_root", lambda: root)
    paths = [str(p) for p in sc.config_search_paths({"XDG_CONFIG_HOME": str(tmp_path / "x")})]
    assert paths[0] == str(root / "configfiles" / "scope.local.toml")
    assert paths[1] == str(root / "configfiles" / "scope.toml")
    assert paths[2] == str(root / "scope.local.toml")
    assert paths[3] == str(root / "scope.toml")
    assert paths[-1].endswith("sgpu/scope.toml"), paths[-1]


def test_the_override_beats_policy_inside_each_directory_not_across_them(monkeypatch,
                                                                        tmp_path):
    from sgpu.scope import config as sc

    root = _checkout(tmp_path)
    monkeypatch.setattr(sc, "_repo_root", lambda: root)
    paths = [str(p) for p in sc.config_search_paths({"XDG_CONFIG_HOME": str(tmp_path / "x")})]
    here, up = str(root / "configfiles"), str(root)
    assert paths.index(here + "/scope.local.toml") < paths.index(here + "/scope.toml")
    assert paths.index(here + "/scope.toml") < paths.index(up + "/scope.local.toml")


def test_the_root_still_resolves_when_configfiles_is_absent(monkeypatch, tmp_path):
    from sgpu.scope import config as sc

    root = _checkout(tmp_path)
    (root / "scope.toml").write_text("[defaults]\n")
    monkeypatch.setattr(sc, "_repo_root", lambda: root)
    assert sc.resolve_config_path(env={"XDG_CONFIG_HOME": str(tmp_path / "x")}) == \
        root / "scope.toml"


def test_every_tool_looks_in_the_same_directory(monkeypatch, tmp_path):
    from sgpu import _cliutil
    from sgpu.store import settings as st
    from sgpu.sweep import settings as sw
    from sgpu.view import settings as vw

    root = str(_checkout(tmp_path))
    for mod, name in ((sw, "sweep"), (vw, "view"), (st, "store")):
        monkeypatch.setattr(mod, "repo_root", lambda root=root: root)
        wanted = "%s/%s/%s.toml" % (root, _cliutil.CONFIG_DIR, name)
        paths = list(mod.config_search_paths())
        assert wanted in paths, (name, paths)
        assert paths.index(wanted) < paths.index("%s/%s.toml" % (root, name)), name


def test_the_working_directory_still_comes_first_for_the_two_that_had_it(monkeypatch,
                                                                        tmp_path):
    from sgpu.store import settings as st
    from sgpu.sweep import settings as sw

    root = str(_checkout(tmp_path))
    monkeypatch.setattr(sw, "repo_root", lambda: root)
    monkeypatch.setattr(st, "repo_root", lambda: root)
    monkeypatch.chdir(tmp_path)
    assert sw.config_search_paths()[0] == "sweep.toml"
    assert st.config_search_paths()[0] == str(tmp_path / "store.toml")


def test_store_has_a_checkout_tier_at_all(monkeypatch, tmp_path):
    from sgpu.store import settings as st

    root = str(_checkout(tmp_path))
    monkeypatch.setattr(st, "repo_root", lambda: root)
    paths = list(st.config_search_paths())
    assert "%s/configfiles/store.toml" % root in paths
    assert "%s/store.toml" % root in paths


@pytest.mark.usefixtures("hermetic_config")
@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
@pytest.mark.parametrize("table, key", [
    ("defaults", "timeout"), ("prometheus", "max_queries_per_second"),
    ("prometheus", "sampling_period"), ("prometheus", "query_burst"),
    ("defaults", "workers"), ("defaults", "days"), ("defaults", "worst_jobs"),
    ("defaults", "max_running_jobs"),
])
def test_a_number_that_is_not_finite_is_refused_by_name(tmp_path, table, key, value):
    path = tmp_path / "scope.toml"
    path.write_text("[%s]\n%s = %s\n" % (table, key, value))
    with pytest.raises(ScopeError, match=r"\[%s\] %s" % (table, key)):
        load_config(str(path))


@pytest.mark.usefixtures("hermetic_config")
@pytest.mark.parametrize("table, key", [("defaults", "timeout"),
                                        ("prometheus", "max_queries_per_second")])
def test_zero_still_means_no_limit(tmp_path, table, key):
    path = tmp_path / "scope.toml"
    path.write_text("[%s]\n%s = 0\n" % (table, key))
    loaded = load_config(str(path))
    assert (loaded.defaults.timeout if key == "timeout" else loaded.max_queries_per_second) == 0


@pytest.mark.parametrize("written", ["1e999", "30.5", "0", "-60", "True"])
def test_a_jobstats_sampling_period_that_is_not_whole_seconds_is_not_used(tmp_path, written):
    (tmp_path / "config.py").write_text(
        'PROM_SERVER = "http://p:9090"\nSAMPLING_PERIOD = %s\n' % written)
    assert config_module._read_site_prometheus(str(tmp_path), required=True) == (
        "http://p:9090", None)


@pytest.mark.parametrize("written", ["30", "30.0"])
def test_a_jobstats_sampling_period_of_whole_seconds_is_used(tmp_path, written):
    (tmp_path / "config.py").write_text(
        'PROM_SERVER = "http://p:9090"\nSAMPLING_PERIOD = %s\n' % written)
    assert config_module._read_site_prometheus(str(tmp_path), required=True) == (
        "http://p:9090", 30)


NOT_TABLES = [("false", "False"), ("0", "0"), ('""', "''"), ("[]", "[]")]


@pytest.mark.parametrize("name", sorted(config_module.KNOWN_SECTIONS))
@pytest.mark.parametrize("value,shown", NOT_TABLES)
def test_a_section_written_as_a_value_is_refused_not_defaulted(tmp_path, name, value, shown):
    path = tmp_path / "scope.toml"
    path.write_text("%s = %s\n" % (name, value))
    with pytest.raises(ScopeError) as raised:
        load_config(str(path), env={})
    assert str(raised.value) == "[%s] must be a table, not %s" % (name, shown)


@pytest.mark.parametrize("value,shown", NOT_TABLES)
@pytest.mark.parametrize("body,expect", [
    ("[thresholds]\npower_w_by_model = %s\n",
     "[thresholds] power_w_by_model must be a table, not %s"),
    ("[thresholds]\nsummary = %s\n", "[thresholds.summary] must be a table of edge names"),
    ("[thresholds]\ntimeslice = %s\n", "[thresholds.timeslice] must be a table of edge names"),
    ("[thresholds.summary]\nwasteful = %s\n",
     "[thresholds.summary.wasteful] must be a table of per-metric cutoffs"),
    ("[eff]\nceiling = %s\n", "[eff] ceiling must be a table, not %s"),
    ("[eff]\nfloor = %s\n", "[eff] floor must be a table per metric"),
    ("[eff.floor]\npower = %s\n", "[eff.floor.power] must be a table"),
    ("[eff]\ncorroborate = %s\n", "[eff] corroborate must be a table"),
])
def test_a_nested_table_written_as_a_value_is_refused_not_defaulted(tmp_path, body, expect,
                                                                   value, shown):
    path = tmp_path / "scope.toml"
    path.write_text(body % value)
    with pytest.raises(ScopeError) as raised:
        load_config(str(path), env={})
    assert (expect % shown if "%s" in expect else expect) in str(raised.value)


@pytest.mark.parametrize("key", ["url", "credentials_file", "site_prom_config_path"])
@pytest.mark.parametrize("value,shown", [("false", "False"), ("0", "0"), ("[]", "[]")])
def test_a_prometheus_path_that_is_not_a_string_is_refused_not_unset(tmp_path, key, value,
                                                                    shown):
    path = tmp_path / "scope.toml"
    path.write_text("[prometheus]\n%s = %s\n" % (key, value))
    with pytest.raises(ScopeError) as raised:
        load_config(str(path), env={})
    assert str(raised.value) == "[prometheus] %s must be a string, not %s" % (key, shown)


@pytest.mark.parametrize("value,shown", [("true", "True"), ("false", "False"),
                                         ('"100"', "'100'")])
@pytest.mark.parametrize("body,where", [
    ("[thresholds]\npower_w = {v}\n", "[thresholds] power_w"),
    ('[thresholds.power_w_by_model]\n"%s" = {v}\n' % H100,
     "[thresholds] power_w_by_model: %s" % H100),
    ("[thresholds.timeslice.wasteful]\ndefault = {v}\n",
     "[thresholds.timeslice.wasteful]: default"),
    ("[thresholds.summary.inefficient]\ngpu = {v}\n", "[thresholds.summary.inefficient]: gpu"),
    ("[eff.floor.power]\ndefault = {v}\n", "[eff.floor.power]: default"),
    ('[eff.floor.power]\ndefault = 100\n"%s" = {v}\n' % H100, "[eff.floor.power]: %s" % H100),
    ("[eff.corroborate]\ngpu = {{ sm_act = {v} }}\n", "[eff.corroborate] gpu: sm_act"),
    ("[defaults]\ntimeout = {v}\n", "[defaults] timeout"),
    ("[prometheus]\nmax_queries_per_second = {v}\n", "[prometheus] max_queries_per_second"),
])
def test_a_number_key_given_a_boolean_or_a_quoted_number_is_refused(tmp_path, body, where,
                                                                    value, shown):
    path = tmp_path / "scope.toml"
    path.write_text(body.format(v=value))
    with pytest.raises(ScopeError) as raised:
        load_config(str(path), env={})
    assert str(raised.value) == "%s = %s is not a number" % (where, shown)


@pytest.mark.parametrize("value,shown", [("true", "True"), ("false", "False"),
                                         ('"10"', "'10'")])
def test_an_edge_given_a_boolean_or_a_quoted_number_is_refused(tmp_path, value, shown):
    path = tmp_path / "scope.toml"
    path.write_text("[thresholds]\nedges = [2, %s, 20, 40]\n" % value)
    with pytest.raises(ScopeError) as raised:
        load_config(str(path), env={})
    assert str(raised.value).startswith("[thresholds] edges: %s is not a number." % shown)


def test_a_palette_entry_given_a_boolean_is_refused(tmp_path):
    path = tmp_path / "scope.toml"
    path.write_text("[plot]\npalette = [196, true]\n")
    with pytest.raises(ScopeError) as raised:
        load_config(str(path), env={})
    assert str(raised.value) == "[plot] palette takes 256-color codes (0-255), not True"


@pytest.mark.parametrize("written", ['""', '"   "'])
@pytest.mark.parametrize("key,wanted", [
    ("url", "the endpoint"),
    ("credentials_file", "the file that holds USER:TOKEN"),
    ("site_prom_config_path", "the directory that holds a jobstats config.py"),
])
def test_an_empty_prometheus_string_is_refused_not_unset(tmp_path, key, wanted, written):
    path = tmp_path / "scope.toml"
    path.write_text("[prometheus]\n%s = %s\n" % (key, written))
    for env in ({}, {"SGPU_SCOPE_PROM_URL": "https://env.example.org"}):
        with pytest.raises(ScopeError) as raised:
            load_config(str(path), env=env)
        assert str(raised.value) == ("[prometheus] %s is empty. Name %s, or remove the key to "
                                     "leave it unset" % (key, wanted))


def test_a_prometheus_string_left_out_stays_unset(tmp_path):
    path = tmp_path / "scope.toml"
    path.write_text("[prometheus]\nsampling_period = 30\n")
    loaded = load_config(str(path), env={})
    assert (loaded.prometheus_url, loaded.prometheus_from) == (None, "")
    assert loaded.site_prom_config_path is None


def test_an_empty_section_still_takes_every_default(tmp_path):
    path = tmp_path / "scope.toml"
    path.write_text("".join("[%s]\n" % name for name in sorted(config_module.KNOWN_SECTIONS)))
    loaded = load_config(str(path), env={})
    defaults = load_config(env={"XDG_CONFIG_HOME": str(tmp_path / "none")})
    assert loaded.thresholds == defaults.thresholds
    assert loaded.defaults == defaults.defaults and loaded.store == defaults.store


def test_a_config_that_is_not_toml_is_refused_by_name(tmp_path):
    path = tmp_path / "scope.toml"
    path.write_text("[prometheus\n")
    with pytest.raises(ScopeError) as raised:
        load_config(str(path), env={})
    assert str(raised.value).startswith("cannot parse %s: " % path)


def test_a_config_that_cannot_be_opened_is_refused_by_name(tmp_path):
    with pytest.raises(ScopeError) as raised:
        load_config(str(tmp_path), env={})
    assert str(raised.value).startswith("cannot read %s: " % tmp_path)


SECRET_URL = '"https://alice:SENTINEL@prom.example.org"'


@pytest.mark.parametrize("body", [
    "[prometheus]\nurl = [%s]\n",
    "[prometheus]\nurl = { href = %s }\n",
    '[prometheus]\nurl = { "alice:SENTINEL@prom.example.org" = true }\n',
    "[prometheus]\ncredentials_file = [%s]\n",
    "[prometheus]\nsite_prom_config_path = [%s]\n",
    "[prometheus]\nsampling_period = %s\n",
    "[prometheus]\nmax_queries_per_second = %s\n",
    "[defaults]\nstate = %s\n",
    "[defaults]\nmin_elapsed = [%s]\n",
    "[defaults]\nverdict_window = %s\n",
    "[report]\nlegend = %s\n",
    "[report]\nsections = [%s]\n",
    "[report]\nverify_windows = [%s]\n",
    "[store]\npath = [{ at = %s }]\n",
    "[store]\nnolock = %s\n",
    '[[store.location]]\npath = "/x"\naccess = %s\n',
    "[site]\ncluster_label = %s\n",
    '[site]\n"alice:SENTINEL@prom.example.org" = "x"\n',
    "[colors]\ngood = %s\n",
    "[gpu]\nsource = [%s]\n",
    "[gpu]\nsource = { at = %s }\n",
    "[eff]\nvote = [%s]\n",
    "[eff]\nfloor = %s\n",
    "[eff.ceiling]\ngpu = %s\n",
    "[eff.corroborate]\ngpu = %s\n",
    "[metrics]\nsummary = [%s]\n",
    "[metrics]\nsummary = %s\n",
    '[metrics.dcgm.x]\nquery = "Q"\nreducer = %s\n',
    '[metrics.dcgm.x]\nquery = "Q"\nscale = %s\n',
    "[plot]\nmetrics = [{ m = %s }]\n",
    "[plot]\npanels = %s\n",
    "[thresholds]\nedges = [%s, 1, 2, 3]\n",
    "[thresholds]\npower_w = %s\n",
    "[thresholds.summary]\nwasteful = %s\n",
    "[thresholds.summary.wasteful]\ndefault = %s\n",
    '[thresholds.summary.wasteful]\n"alice:SENTINEL@prom.example.org" = 2\n',
    '[eff.floor."alice:SENTINEL@prom.example.org"]\n',
    '[eff.floor."alice:SENTINEL@prom.example.org"]\ndefault = "x"\n',
    '[eff.floor.power]\ndefault = 100\n"alice:SENTINEL@prom.example.org" = "x"\n',
    '[eff]\nvote = ["alice:SENTINEL@prom.example.org"]\n'
    '[eff.floor."alice:SENTINEL@prom.example.org"]\ndefault = 1\n',
    '[eff.corroborate]\n"alice:SENTINEL@prom.example.org" = { sm_act = "x" }\n',
    '[eff.corroborate]\ngpu = { "alice:SENTINEL@prom.example.org" = "x" }\n',
    '[thresholds.power_w_by_model]\n"alice:SENTINEL@prom.example.org" = "x"\n',
    '[metrics.dcgm]\n"alice:SENTINEL@prom.example.org" = 1\n',
    '[metrics.dcgm."alice:SENTINEL@prom.example.org"]\nquery = "Q"\nreducer = "x"\n',
    '[metrics.nvml."alice:SENTINEL@prom.example.org"]\nquery = "Q"\nbogus = 1\n',
    '[metrics.cgroup."alice:SENTINEL@prom.example.org"]\nquery = "Q"\nkind = "x"\n',
    '[metrics]\nsummary = ["nosuch"]\n'
    '[metrics.dcgm."alice:SENTINEL@prom.example.org"]\nquery = "Q"\n',
    '[metrics]\nsummary = ["alice:sentinel@prom.example.org"]\n'
    '[metrics.dcgm."alice:sentinel@prom.example.org"]\nquery = "Q"\n'
    '[metrics.cgroup."alice:sentinel@prom.example.org"]\nquery = "Q"\n',
])
def test_a_refused_value_never_repeats_a_credential(tmp_path, body):
    path = tmp_path / "scope.toml"
    path.write_text(body.replace("%s", SECRET_URL))
    with pytest.raises(ScopeError) as raised:
        load_config(str(path), env={})
    assert "SENTINEL" not in str(raised.value).upper()
