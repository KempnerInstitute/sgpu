import pathlib
import re

import pytest

try:
    import tomllib as toml
except ModuleNotFoundError:
    import tomli as toml

ROOT = pathlib.Path(__file__).resolve().parents[1]

SHARD_SUFFIX = ".sqlite3"


def _load(directory: pathlib.Path, name: str):
    path = directory / name
    if not path.is_file():
        return None
    with path.open("rb") as handle:
        return toml.load(handle)


def _locations(table):
    return list(((table or {}).get("store") or {}).get("location") or ())


def _split(table):
    """(primary, replicas) from a scope config's [[store.location]] list, in written order."""
    written = [one["path"] for one in _locations(table)
               if one.get("access", "read-write") != "read"]
    read = [one["path"] for one in _locations(table)
            if one.get("access", "read-write") == "read"]
    return written, read


def _under(path: str, directory: str) -> bool:
    directory = directory.rstrip("/")
    return path == directory or path.startswith(directory + "/")


def layout_problems(directory: pathlib.Path, min_replicas: int = 2) -> list[str]:
    """Every way a site's archive and sweep store layout breaks the replication policy.

    One read-write archive location listed first, at least ``min_replicas`` read-only
    copies, the collector writing to that primary with its parts on the same filesystem,
    a local override that declares the same locations, and a sweep store and replicas that
    live in those same locations in the same order.
    """
    scope = _load(directory, "scope.toml")
    if scope is None:
        return ["no scope.toml"]
    problems = []
    written, read = _split(scope)
    if len(written) != 1:
        problems.append("%d writable locations, not one" % len(written))
    if len(read) < min_replicas:
        problems.append("%d read-only replicas, fewer than %d" % (len(read), min_replicas))
    ordered = [one["path"] for one in _locations(scope)]
    if written and ordered and ordered[0] != written[0]:
        problems.append("the read list starts with %s, not the primary" % ordered[0])
    store = _load(directory, "store.toml")
    if store is not None and written:
        settings = store.get("store") or {}
        if settings.get("collect_to") != written[0]:
            problems.append("collect_to %s is not the primary %s"
                            % (settings.get("collect_to"), written[0]))
        parts = settings.get("parts_to")
        if parts is not None and not _under(parts, written[0]):
            problems.append("parts_to %s is outside the primary" % parts)
    local = _load(directory, "scope.local.toml")
    if local is not None and _split(local) != (written, read):
        problems.append("scope.local.toml declares other locations than scope.toml")
    sweep = _load(directory, "sweep.toml")
    paths = (sweep or {}).get("paths") or {}
    db, replicas = paths.get("db"), list(paths.get("db_replicas") or ())
    if db and written:
        if not _under(db, written[0]):
            problems.append("the sweep store %s is outside the primary" % db)
        if len(replicas) != len(read):
            problems.append("%d sweep replicas for %d archive replicas"
                            % (len(replicas), len(read)))
        for replica, place in zip(replicas, read):
            if not _under(replica, place):
                problems.append("sweep replica %s is not in %s" % (replica, place))
    if str(paths.get("base", "")).endswith(SHARD_SUFFIX):
        problems.append("[paths] base names a database, not a directory")
    return problems


def _site(tmp_path, scope, store="", sweep="", local=None):
    (tmp_path / "scope.toml").write_text(scope)
    if store:
        (tmp_path / "store.toml").write_text(store)
    if sweep:
        (tmp_path / "sweep.toml").write_text(sweep)
    if local is not None:
        (tmp_path / "scope.local.toml").write_text(local)
    return tmp_path


GOOD_SCOPE = """
[[store.location]]
path = "/srv/archive"
access = "read-write"
[[store.location]]
path = "/replica/one"
access = "read"
[[store.location]]
path = "/replica/two"
access = "read"
"""

GOOD_STORE = '[store]\ncollect_to = "/srv/archive"\nparts_to = "/srv/archive/parts"\n'

GOOD_SWEEP = """
[paths]
base = "/scratch/out"
db = "/srv/archive/idle.sqlite3"
db_replicas = ["/replica/one/idle.sqlite3", "/replica/two/idle.sqlite3"]
"""


def test_a_consistent_site_layout_has_no_problems(tmp_path):
    assert layout_problems(_site(tmp_path, GOOD_SCOPE, GOOD_STORE, GOOD_SWEEP,
                                 local=GOOD_SCOPE)) == []


@pytest.mark.parametrize("scope,store,sweep,local,expected", [
    (GOOD_SCOPE.replace('"read"\n[[store.location]]\npath = "/replica/two"', '"read-write"\n'
                        '[[store.location]]\npath = "/replica/two"'),
     GOOD_STORE, GOOD_SWEEP, None, "2 writable locations"),
    (GOOD_SCOPE.split("[[store.location]]\npath = \"/replica/two\"")[0], GOOD_STORE, "", None,
     "1 read-only replicas"),
    ("\n".join(GOOD_SCOPE.splitlines()[4:7] + GOOD_SCOPE.splitlines()[1:4]
               + GOOD_SCOPE.splitlines()[7:]), GOOD_STORE, "", None, "not the primary"),
    (GOOD_SCOPE, GOOD_STORE.replace('collect_to = "/srv/archive"', 'collect_to = "/elsewhere"'),
     "", None, "collect_to /elsewhere"),
    (GOOD_SCOPE, GOOD_STORE.replace("/srv/archive/parts", "/scratch/parts"), "", None,
     "parts_to /scratch/parts is outside"),
    (GOOD_SCOPE, GOOD_STORE, GOOD_SWEEP.replace("/srv/archive/idle", "/scratch/idle"), None,
     "outside the primary"),
    (GOOD_SCOPE, GOOD_STORE, GOOD_SWEEP.replace(', "/replica/two/idle.sqlite3"', ""), None,
     "1 sweep replicas for 2"),
    (GOOD_SCOPE, GOOD_STORE, GOOD_SWEEP.replace('"/replica/one/idle.sqlite3", '
                                                '"/replica/two/idle.sqlite3"',
                                                '"/replica/two/idle.sqlite3", '
                                                '"/replica/one/idle.sqlite3"'), None,
     "is not in /replica/one"),
    (GOOD_SCOPE, GOOD_STORE, GOOD_SWEEP.replace('base = "/scratch/out"',
                                                'base = "/scratch/out.sqlite3"'), None,
     "names a database"),
    (GOOD_SCOPE, GOOD_STORE, "", GOOD_SCOPE.replace("/replica/two", "/replica/three"),
     "scope.local.toml declares other locations"),
])
def test_each_broken_rule_is_reported(tmp_path, scope, store, sweep, local, expected):
    problems = layout_problems(_site(tmp_path, scope, store, sweep, local))
    assert any(expected in problem for problem in problems), problems


def test_the_kempner_profile_keeps_the_replication_policy():
    assert layout_problems(ROOT / "examples" / "kempner-fas") == []


def test_a_local_site_directory_keeps_the_replication_policy():
    """A source checkout deployment keeps its site files, untracked, in configfiles/."""
    site = ROOT / "configfiles"
    if not (site / "scope.toml").is_file():
        pytest.skip("no site configuration in configfiles/")
    assert layout_problems(site) == []


@pytest.mark.parametrize("script", ("bin/store/env.sh", "bin/sweep/env.sh"))
def test_env_sh_names_no_site_path_of_its_own(script):
    """sbatch exports the shell environment, which beats the TOML, so env files name no path."""
    text = (ROOT / script).read_text()
    stray = re.findall(r"(?<![\w$}])/(?:n|srv|scratch|home|data|lustre|gpfs)/[\w./-]+", text)
    assert not stray, "%s writes down %s; ask the tool instead" % (script, stray)
