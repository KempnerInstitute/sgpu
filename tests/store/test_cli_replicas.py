import os
import time
from contextlib import closing

import pytest

from sgpu.scope import config as jconfig
from sgpu.scope import store
from sgpu.store import cli


class _Site:
    def __init__(self, primary, replicas):
        self.primary, self.replicas = primary, replicas


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A scope config naming one read-write archive and two read-only replicas of it."""
    primary = tmp_path / "primary"
    replicas = [tmp_path / "copy-a", tmp_path / "copy-b"]
    for one in [primary] + replicas:
        one.mkdir()
    blocks = ['[[store.location]]\npath = "%s"\naccess = "read-write"\n' % primary]
    blocks += ['[[store.location]]\npath = "%s"\naccess = "read"\n' % one for one in replicas]
    config = tmp_path / "scope.toml"
    config.write_text("\n".join(blocks))
    monkeypatch.setenv("SGPU_SCOPE_CONFIG", str(config))
    monkeypatch.setattr(jconfig, "_active", None)
    return _Site(primary, replicas)


def _shard(path):
    with closing(store.connect(str(path))) as db, db:
        store.pin_grid(db, 7200, 60, "")
        store.write_run(db, cluster="", step=60, job=store.Job(
            jobid_raw=1, run_start=1_000_000, jobid="1", state="COMPLETED",
            partition="kempner", user="alice", gpus_alloc=1, nodes=1,
            started_at=1_000_000, ended_at=1_000_600, elapsed_s=600))
    when = time.time() - 2 * 86400
    os.utime(str(path), (when, when))


def test_config_lists_every_replica_on_a_line_of_its_own(site, capsys):
    assert cli.main(["config", "--store", str(site.primary)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "archive  %s" % site.primary in lines
    at = lines.index("replicas %s" % site.replicas[0])
    assert lines[at + 1] == "%-8s %s" % ("", site.replicas[1])


def test_config_path_replicas_prints_one_replica_per_line(site, capsys):
    assert cli.main(["config", "path", "replicas"]) == 0
    assert capsys.readouterr().out.splitlines() == [str(one) for one in site.replicas]


def test_a_backup_replicates_into_every_read_only_location(site, capsys):
    _shard(site.primary / "series-2026-01.sqlite3")
    assert cli.main(["backup", "--store", str(site.primary)]) == 0
    out = capsys.readouterr().out
    for one in site.replicas:
        assert "  -> %s" % one in out, out
        assert (one / "series-2026-01.sqlite3").exists()
    assert "2 copied, 0 already current, 0 failed" in out
    assert not (site.primary / cli.BACKUP_DIR).exists(), "a copy went beside the archive too"


def test_touch_only_moves_the_dates_in_every_replica(site, capsys):
    _shard(site.primary / "series-2026-01.sqlite3")
    assert cli.main(["backup", "--store", str(site.primary)]) == 0
    for one in site.replicas:
        stale = time.time() - 60 * 86400
        os.utime(str(one / "series-2026-01.sqlite3"), (stale, stale))
    capsys.readouterr()
    assert cli.main(["backup", "--store", str(site.primary), "--touch-only"]) == 0
    out = capsys.readouterr().out
    assert all("  -> %s" % one in out for one in site.replicas), out
    assert "2 copy date(s) moved forward, 0 failed" in out


def test_collect_will_not_write_into_a_read_only_replica(site, capsys):
    code = cli.main(["collect", "--store", str(site.replicas[0]), "--month", "2026-08",
                     "--dry-run"])
    assert code == 2
    assert "access = 'read'" in capsys.readouterr().err
