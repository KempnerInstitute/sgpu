import dataclasses
import os
import pathlib
import re

import pytest

from sgpu.scope import config as scope_config
from sgpu.scope import source as scope_source
from sgpu.store import settings as store_settings
from sgpu.sweep import (
    email_user,
    health_gate,
    kill_jobs,
    operator_gate,
    records,
    settings,
    status_page,
    sweep,
    vocabulary,
)
from sgpu.view import config_cmd as view_config_cmd
from sgpu.view import settings as view_settings

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
REFERENCE = ROOT / "docs" / "configuration.md"

PROFILES = ("generic", "kempner-fas")
MIN_REPLICAS = {"generic": 1, "kempner-fas": 2}

SWEEP_FILES = ("sweep.toml", "sweep-enforce.toml", "sweep-email.toml")
HEALTH_FILE = "sweep-health-gate.toml"
TOML_FILES = ("scope.toml", "store.toml", "view.toml") + SWEEP_FILES + (HEALTH_FILE,)
TEMPLATES = ("email_template.txt", "email_template.html")

SWEEP_TABLES = {
    "paths": settings.PathSettings,
    "store": settings.StoreSettings,
    "query": settings.QuerySettings,
    "kill": kill_jobs.KillSettings,
    "mail": email_user.MailSettings,
    "operator": operator_gate.OperatorSettings,
}
SHARED_TABLES = ("query", "paths", "store", "operator")
NESTED_KILL = ("only", "never")

RESERVED_DOMAINS = ("example.org", "example.com")
PUBLIC_ADDRESSES = frozenset({"rchelp@rc.fas.harvard.edu"})
DOCUMENTED_ADDRESSES = frozenset({"sgpu-sweep@localhost", "USER@DOMAIN"})
ADDRESS = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+")
LAB_PATH = re.compile(r"/n/[^/\s\"']+/LABS/([^/\s\"']+)|/n/netscratch/([^/\s\"']+)")
TOML_STRING = re.compile(r'"(?:[^"\\]|\\.)*"|\'[^\']*\'')
PLACEHOLDER = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
BARE_KEY = re.compile(r"[a-z][a-z0-9_]*")

SAMPLE = {"user": "alice", "jobs": 1, "partitions": [
    {"partition": "gpu", "jobs": [{"jobid": "4242", "gpus": 2, "account": "lab",
                                   "status": "planned",
                                   "metrics": {"CPU%": 0.4, "GPU%": 0.0, "SM_ACT%": 0.0},
                                   "summary": "never ran: peak 0.0"}]}]}

DOCUMENTED_SETTINGS = (sweep.Settings, settings.PathSettings, settings.StoreSettings,
                       settings.QuerySettings, kill_jobs.KillSettings, email_user.MailSettings,
                       operator_gate.OperatorSettings, health_gate.HealthBounds,
                       status_page.StatusBounds, store_settings.Settings,
                       view_settings.ViewSettings, view_settings.SelectSettings,
                       scope_config.Store, scope_config.Site, scope_config.Defaults,
                       scope_config.Report, scope_config.Plot)


def example(profile, name):
    return EXAMPLES / profile / name


def read_toml(path):
    assert path.is_file(), path
    return records.load_toml(str(path))


def example_files():
    return sorted(p for p in EXAMPLES.rglob("*") if p.is_file())


def inside(path, root):
    return path == root or path.startswith(root.rstrip("/") + "/")


def prose_of(text):
    return re.sub(r"`[^`\n]*`", "", re.sub(r"```.*?```", "", text, flags=re.S))


def keys_of(table):
    for key, value in table.items():
        if isinstance(value, dict):
            yield from keys_of(value)
        elif isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
            for item in value:
                yield from keys_of(item)
        else:
            yield key


def documented(name, reference):
    return re.search(r"`[^`\n]*\b%s\b[^`\n]*`" % re.escape(name), reference)


@pytest.fixture
def sweep_config(monkeypatch):
    def use(path):
        monkeypatch.setenv(settings.CONFIG_ENV, str(path))
        settings._CONFIG_CACHE.clear()
        return settings.config()

    yield use
    settings._CONFIG_CACHE.clear()


@pytest.fixture
def scope_catalogs():
    yield
    scope_config.build_catalogs({}, scope_source.DEFAULT_PREFERENCE,
                                scope_source.DEFAULT_HOST_PREFERENCE)


@pytest.mark.parametrize("profile", PROFILES)
def test_a_profile_has_every_file(profile):
    missing = [name for name in TOML_FILES + TEMPLATES if not example(profile, name).is_file()]
    assert not missing, missing


@pytest.mark.parametrize("path", sorted(EXAMPLES.rglob("*.toml")),
                         ids=lambda p: p.relative_to(EXAMPLES).as_posix())
def test_no_example_toml_carries_a_comment(path):
    commented = [number for number, line in enumerate(path.read_text().splitlines(), 1)
                 if "#" in TOML_STRING.sub('""', line)]
    assert not commented, "%s: comment on line(s) %s" % (path.name, commented)


@pytest.mark.usefixtures("scope_catalogs")
@pytest.mark.parametrize("profile", PROFILES)
def test_the_scope_example_loads(profile, capsys):
    path = example(profile, "scope.toml")
    cfg = scope_config.load_config(str(path))
    assert cfg.source_path == path
    assert capsys.readouterr().err == "", "the loader printed a note about the file"
    assert cfg.prometheus_url or cfg.site_prom_config_path
    assert cfg.store.location


@pytest.mark.usefixtures("scope_catalogs")
@pytest.mark.parametrize("profile, label", [("generic", ""), ("kempner-fas", "slurm_cluster")])
def test_each_scope_example_names_its_cluster_label(profile, label):
    path = example(profile, "scope.toml")
    assert re.search(r"^cluster_label = ", path.read_text(), re.M), "set it, not the default"
    assert scope_config.load_config(str(path)).site.cluster_label == label


def test_the_packaged_scope_example_is_the_generic_profile():
    generic = example("generic", "scope.toml").read_bytes()
    assert (ROOT / "src" / "sgpu" / "scope" / "config.example.toml").read_bytes() == generic
    assert scope_config.example_config_text().encode() == generic


def test_the_view_example_is_the_generic_profile():
    assert view_config_cmd.EXAMPLE == example("generic", "view.toml").read_text()


@pytest.mark.parametrize("profile", PROFILES)
def test_the_store_example_loads(profile, monkeypatch):
    monkeypatch.setenv(store_settings.CONFIG_ENV, str(example(profile, "store.toml")))
    chosen = store_settings.load()
    assert store_settings.partitions_to_collect(chosen)
    int(chosen.mode, 8)
    assert not chosen.cluster, "sgpu scope reads the archive under the empty cluster label"


@pytest.mark.parametrize("profile", PROFILES)
def test_the_view_example_loads(profile):
    path = str(example(profile, "view.toml"))
    view_settings.clear_cache()
    try:
        view = view_settings.view_settings(path)
        select = view_settings.select_settings(path)
    finally:
        view_settings.clear_cache()
    assert select.mode in ("running", "finished")
    view_settings.parse_duration(view.window)
    if select.min_elapsed:
        view_settings.parse_duration(select.min_elapsed)


@pytest.mark.parametrize("name", SWEEP_FILES)
@pytest.mark.parametrize("profile", PROFILES)
def test_every_sweep_table_loads(profile, name, sweep_config):
    path = example(profile, name)
    table = sweep_config(path)
    assert set(table) <= set(SWEEP_TABLES) | {"sweep"}, sorted(table)
    for section, cls in SWEEP_TABLES.items():
        settings.section(table, section, cls)
    chosen = sweep.settings_from(str(path))
    for text in (chosen.window, chosen.min_elapsed, chosen.min_idle):
        if text:
            scope_config.parse_duration(text)
    per_partition = {key for key, value in (table.get("kill") or {}).items()
                     if isinstance(value, dict) and key not in NESTED_KILL}
    assert per_partition <= set(chosen.partitions), "a [kill.PARTITION] table no sweep reads"
    for partition in chosen.partitions:
        settings.section(table, "kill", kill_jobs.KillSettings, partition)
        kill_jobs.kill_labels(partition)
    mail = email_user.mail_settings()
    scope_config.parse_duration(mail.since)
    assert (mail.notify or vocabulary.DECIDED) in vocabulary.NOTIFY
    email_user.transport()
    kill_jobs.kill_labels()
    settings.query_zone()
    int(settings.store_mode(), 8)
    assert settings.layout().db


@pytest.mark.parametrize("profile", PROFILES)
def test_only_the_kill_stage_file_may_cancel(profile, sweep_config):
    sweep_config(example(profile, "sweep-enforce.toml"))
    gate = kill_jobs.kill_gate()
    assert gate.only_required and gate.only.given, "the kill stage names an explicit allowlist"
    allowed = {"partition": (gate.only.partitions or ["p"])[0],
               "account": (gate.only.accounts or ["a"])[0],
               "user": (gate.only.users or ["u"])[0]}
    assert gate.blocks(**allowed) is None
    for name in ("sweep.toml", "sweep-email.toml"):
        sweep_config(example(profile, name))
        assert kill_jobs.kill_gate().blocks(**allowed), "%s must permit no cancellation" % name


@pytest.mark.parametrize("profile", PROFILES)
def test_only_the_email_stage_file_may_send_to_users(profile, sweep_config):
    sweep_config(example(profile, "sweep.toml"))
    with pytest.raises(settings.ConfigError):
        email_user.check_audience(settings.EXECUTE)
    sweep_config(example(profile, "sweep-email.toml"))
    assert email_user.check_audience(settings.EXECUTE) == ""


@pytest.mark.parametrize("profile", PROFILES)
def test_the_health_gate_example_loads(profile):
    table = read_toml(example(profile, HEALTH_FILE))
    assert set(table) == {"health"}
    partitions = sweep.settings_from(str(example(profile, "sweep.toml"))).partitions
    assert partitions
    per_partition = {key for key, value in table["health"].items()
                     if isinstance(value, dict) and key != "status"}
    assert per_partition <= set(partitions), "a [health.PARTITION] table no sweep reads"
    for partition in partitions:
        bounds = health_gate.bounds_for(partition, table)
        status_page.listed(bounds.status, partition)
        scope_config.parse_duration(bounds.maint_grace)
        if bounds.max_evidence_age:
            scope_config.parse_duration(bounds.max_evidence_age)
        shares = [value for field, value in dataclasses.asdict(bounds).items()
                  if field.endswith(("_share", "_ratio")) or field == "min_coverage"]
        assert all(0 <= value <= 1 for value in shares), shares


def test_the_storage_example_in_the_reference_turns_the_check_on(tmp_path):
    blocks = [block for block in re.findall(r"```toml\n(.*?)```", REFERENCE.read_text(), re.S)
              if "storage_paths" in block]
    assert blocks, "the reference shows no storage example"
    partition = sweep.settings_from(str(example("kempner-fas", "sweep.toml"))).partitions[0]
    for number, block in enumerate(blocks):
        added = tmp_path / ("storage-%d.toml" % number)
        added.write_text("[health]\n" + block)
        table = read_toml(example("kempner-fas", HEALTH_FILE))
        table["health"].update(read_toml(added)["health"])
        bounds = health_gate.bounds_for(partition, table)
        assert bounds.storage_paths, "copying the example leaves the storage check off"


@pytest.mark.parametrize("profile", PROFILES)
def test_the_templates_carry_the_required_placeholders(profile):
    plain = example(profile, "email_template.txt").read_text()
    html = example(profile, "email_template.html").read_text()
    assert "${OUTCOME}" in plain or "${OUTCOME_BRIEF}" in plain
    assert "${JOBS_TABLE}" in html or "${JOBS}" in html
    assert plain.startswith("Subject:")
    assert not re.search(r"(?im)^\s*Subject:", html), "one message has one subject"
    assert "<!--" not in html
    assert "<style" not in html.lower() and "<link" not in html.lower(), "inline styles only"
    assert "${JOBS_TABLE}" not in plain
    known = set(email_user.html_fields(SAMPLE, "B1"))
    for half, text in (("plain", plain), ("html", html)):
        lone = re.findall(r"\$(?!\{)", text.replace("$$", ""))
        assert not lone, "%s: a literal dollar is written $$" % half
        unknown = set(PLACEHOLDER.findall(text)) - known
        assert not unknown, "%s: %s" % (half, sorted(unknown))
    long = [line for line in plain.splitlines() if len(line) > 78]
    assert not long, long


@pytest.mark.parametrize("name", TEMPLATES)
@pytest.mark.parametrize("profile", PROFILES)
def test_a_template_claims_only_the_idle_time_the_policy_requires(profile, name):
    """A job qualifies on idle time longer than [sweep] min_idle, which can be shorter than
    the window, so no notice may say the GPU was idle for the whole window."""
    text = " ".join(example(profile, name).read_text().split())
    assert "whole measurement window" not in text
    assert "idle for longer than the minimum idle time set for this cluster" in text


@pytest.mark.parametrize("profile", PROFILES)
def test_a_notice_composes_from_the_email_stage_file(profile, sweep_config, capsys):
    sweep_config(example(profile, "sweep-email.toml"))
    assert email_user.template_path() == str(example(profile, "email_template.txt"))
    assert email_user.html_template_path() == str(example(profile, "email_template.html"))
    message = email_user.compose(SAMPLE, "alice@example.org", "B1")
    plain = email_user.plain_body(message)
    html = email_user.html_body(message)
    for part in (message["Subject"], plain, html):
        assert "${" not in part
    assert "4242" in plain and "4242" in html
    assert capsys.readouterr().err == ""


@pytest.mark.usefixtures("scope_catalogs")
@pytest.mark.parametrize("profile", PROFILES)
def test_the_archive_layout_is_consistent(profile, monkeypatch, sweep_config):
    locations = scope_config.load_config(str(example(profile, "scope.toml"))).store.location
    assert locations[0].access == "read-write", "the one writable location is listed first"
    assert [one for one in locations if one.writable] == [locations[0]]
    replicas = [one.path for one in locations[1:]]
    assert all(one.access == "read" for one in locations[1:])
    assert len(replicas) >= MIN_REPLICAS[profile]
    primary = locations[0].path

    monkeypatch.setenv(store_settings.CONFIG_ENV, str(example(profile, "store.toml")))
    chosen = store_settings.load()
    assert chosen.collect_to == primary
    assert inside(store_settings.parts_path(chosen), primary)

    for name in SWEEP_FILES:
        sweep_config(example(profile, name))
        layout = settings.layout()
        assert inside(layout.db, primary), name
        assert len(layout.replicas) == len(replicas), name
        for copy, location in zip(layout.replicas, replicas):
            assert inside(copy, location), (name, copy, location)
            assert os.path.basename(copy) == os.path.basename(layout.db), name


@pytest.mark.parametrize("profile", PROFILES)
def test_the_stage_files_agree_with_the_sweep(profile, sweep_config):
    tables = {name: read_toml(example(profile, name)) for name in SWEEP_FILES}
    for section in SHARED_TABLES:
        found = {name: tables[name].get(section) for name in SWEEP_FILES}
        assert len({repr(table) for table in found.values()}) == 1, (section, found)
    assert tables["sweep.toml"]["sweep"] == tables["sweep-enforce.toml"]["sweep"]
    labels = {}
    for name in ("sweep.toml", "sweep-enforce.toml"):
        sweep_config(example(profile, name))
        labels[name] = kill_jobs.kill_labels()
    assert labels["sweep.toml"] == labels["sweep-enforce.toml"], "the health gate judged these"


def test_no_address_outside_the_reserved_domains():
    found = {}
    for path in example_files() + [REFERENCE]:
        allowed = PUBLIC_ADDRESSES | (DOCUMENTED_ADDRESSES if path == REFERENCE else set())
        for match in ADDRESS.finditer(path.read_text()):
            address = match.group(0).rstrip(".")
            domain = address.rsplit("@", 1)[1].lower()
            reserved = any(domain == d or domain.endswith("." + d) for d in RESERVED_DOMAINS)
            if not reserved and address not in allowed:
                found.setdefault(path.relative_to(ROOT).as_posix(), []).append(address)
    assert not found, found


def test_lab_directories_are_placeholders():
    named = {}
    for path in sorted((EXAMPLES / "kempner-fas").iterdir()) + [REFERENCE]:
        text = path.read_text().replace("&lt;", "<").replace("&gt;", ">")
        for match in LAB_PATH.finditer(text):
            if (match.group(1) or match.group(2)) != "<lab>":
                named.setdefault(path.name, []).append(match.group(0))
    assert not named, named


def test_the_reference_documents_every_setting():
    reference = REFERENCE.read_text()
    names = {field.name for cls in DOCUMENTED_SETTINGS for field in dataclasses.fields(cls)}
    names |= set(scope_config.COLOR_ROLES)
    missing = sorted(name for name in names if not documented(name, reference))
    assert not missing, missing


def test_the_reference_documents_every_example_key():
    reference = REFERENCE.read_text()
    missing = set()
    for path in EXAMPLES.rglob("*.toml"):
        for key in keys_of(read_toml(path)):
            if BARE_KEY.fullmatch(key) and not documented(key, reference):
                missing.add(key)
    assert not missing, sorted(missing)


@pytest.mark.parametrize("path", [REFERENCE, EXAMPLES / "README.md"]
                         + [example(p, t) for p in PROFILES for t in TEMPLATES],
                         ids=lambda p: p.relative_to(ROOT).as_posix())
def test_the_reference_and_examples_follow_the_style_rules(path):
    text = path.read_text()
    prose = prose_of(text)
    assert "—" not in text, "no em dash"
    assert " -- " not in prose, "no double hyphen as a dash"
    assert "**" not in prose and "<strong" not in text and "<em>" not in text, "no emphasis"
    assert not re.search(r"\b(TODO|TBD)\b", text)
