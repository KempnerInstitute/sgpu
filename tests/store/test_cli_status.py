import os
from contextlib import closing

import pytest

from sgpu.scope import store
from sgpu.store import cli, settings

AUGUST = 1_785_542_400


def _shard(path, windows=()):
    with closing(store.connect(str(path))) as db, db:
        store.pin_grid(db, 7200, 60, "")
        store.write_run(db, cluster="", step=60, job=store.Job(
            jobid_raw=41, run_start=AUGUST, jobid="41", state="COMPLETED",
            partition="kempner", user="alice", gpus_alloc=1, nodes=1,
            started_at=AUGUST, ended_at=AUGUST + 600, elapsed_s=600))
        for start, status in windows:
            store.mark_window(db, cluster="", window_start=start, window_seconds=7200, step=60,
                              metrics=["smact"], partitions=["kempner"], status=status,
                              counters={}, presence="bare")
    return path


def _status_of(root, capsys):
    assert cli.main(["status", "--store", str(root)]) == 0
    return capsys.readouterr().out.splitlines()


def test_status_describes_a_shard_by_its_grid_windows_runs_and_span(tmp_path, capsys):
    shard = _shard(tmp_path / "series-2026-08.sqlite3",
                   windows=[(AUGUST, "complete"), (AUGUST + 7200, "partial")])
    os.chmod(str(shard), 0o644)
    lines = [line.strip() for line in _status_of(tmp_path, capsys)]
    assert "%s: 1 shard(s), newest first" % tmp_path in lines
    assert "mode      0644" in lines
    assert "grid      window=7200s step=60s cluster=" in lines
    assert "windows   2 (1 complete)" in lines
    assert "runs      1" in lines
    assert "covers    2026-08-01 00:00 .. 2026-08-01 02:00" in lines


def test_status_shows_an_unknown_start_for_a_window_the_platform_cannot_show(tmp_path, capsys):
    _shard(tmp_path / "series-2026-08.sqlite3",
           windows=[(-7200, "complete"), (AUGUST, "partial")])
    lines = [line.strip() for line in _status_of(tmp_path, capsys)]
    assert "covers    ? .. 2026-08-01 00:00" in lines


def test_status_flags_a_shard_other_users_cannot_read(tmp_path, capsys):
    shard = _shard(tmp_path / "series-2026-08.sqlite3")
    os.chmod(str(shard), 0o600)
    lines = _status_of(tmp_path, capsys)
    assert any("0600" in line and "not world-readable" in line for line in lines), lines
    assert not any(line.strip().startswith("covers") for line in lines), (
        "a shard with no windows claimed a span")


def test_config_prints_every_path_this_configuration_resolves_to(tmp_path, capsys):
    assert cli.main(["config", "--store", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "config : %s" % os.environ[settings.CONFIG_ENV]
    assert "archive  %s" % tmp_path in lines
    assert "parts    %s" % os.path.join(settings.default_store_path(), settings.PARTS_DIR) \
        in lines
    assert "backfill <none>" in lines
    assert "replicas <none>" in lines


@pytest.mark.parametrize("body,expect", [
    ("store = false\n", "[store] must be a table, not False"),
    ("store = []\n", "[store] must be a table, not []"),
    ("[store]\ncollect_to = false\n", "[store] collect_to must be a string, not False"),
])
def test_config_refuses_a_store_table_written_wrong(tmp_path, monkeypatch, capsys, body, expect):
    path = tmp_path / "store.toml"
    path.write_text(body)
    monkeypatch.setenv(settings.CONFIG_ENV, str(path))
    assert cli.main(["config"]) == 2
    said = capsys.readouterr()
    assert "sgpu store: error: %s" % expect in said.err
    assert "archive" not in said.out


def test_config_path_prints_that_path_alone_for_the_shell(tmp_path, capsys):
    assert cli.main(["config", "path", "archive", "--store", str(tmp_path)]) == 0
    assert capsys.readouterr().out == "%s\n" % tmp_path


def test_config_with_a_path_it_does_not_know_is_a_usage_error(capsys):
    for words in (["path", "logs"], ["path"], ["where", "archive"]):
        assert cli.main(["config"] + words) == 2, words
        said = capsys.readouterr()
        assert said.out == ""
        assert "usage: sgpu store config [path {archive|parts|backfill|replicas}]" in said.err


def test_no_command_prints_the_help_and_is_a_usage_error(capsys):
    assert cli.main([]) == 2
    out = capsys.readouterr().out
    assert out.startswith("usage: sgpu store")
    for command in ("collect", "status", "merge", "refresh-identity", "slices", "verify",
                    "backup", "config"):
        assert command in out, command
