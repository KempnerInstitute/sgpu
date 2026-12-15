import sqlite3
import types

import pytest

from sgpu.scope import store, store_worker
from sgpu.store import cli, collect

AUGUST = 1_785_542_400


class _Run:
    def __init__(self, raw, start, end):
        self.jobid, self.jobid_raw = str(raw), raw
        self.start, self.end, self.duration = start, end, end - start
        self.gpus, self.unfinished = 1, False
        self.state, self.partition, self.user = "COMPLETED", "kempner", "alice"
        self.account, self.qos, self.gpu_model, self.nodes = "lab", "normal", "H200", "1"
        self.submitted, self.eligible = start - 3600, start - 1800
        self.timelimit, self.timelimit_s = "1-00:00:00", 86400
        self.cpus, self.mem_bytes = 16, 64 * 1024 ** 3


@pytest.fixture
def opened(monkeypatch):
    """Every connection the archive code opens, held so a test can see that it was closed."""
    made = []
    real = store.sqlite3.connect

    def tracking(*args, **kwargs):
        db = real(*args, **kwargs)
        made.append(db)
        return db

    monkeypatch.setattr(store.sqlite3, "connect", tracking)
    return made


def _left_open(made):
    still = []
    for db in made:
        try:
            db.total_changes
        except sqlite3.ProgrammingError:
            continue
        still.append(db)
    return still


@pytest.fixture
def cluster(monkeypatch):
    """sacct and Prometheus answering for runs in August, one per day."""
    runs = [_Run(40 + day, AUGUST + day * 86400, AUGUST + day * 86400 + 3600)
            for day in range(3)]
    monkeypatch.setattr(collect, "runs_ending_in",
                        lambda began, ended, partitions, timeout, report_failures=False: (
                            [r for r in runs if began <= r.end <= ended], 0))
    monkeypatch.setattr(collect, "fetch_run",
                        lambda client, record, specs, host_specs, timeout, step=None:
                        collect.RunData(job=collect.job_of(record), cards=[], nodes=[],
                                        fragments=[], figures=[], step=60))
    monkeypatch.setattr("sgpu.scope.prometheus.client_from_config",
                        lambda cfg, timeout: types.SimpleNamespace(sampling_period=60))
    return runs


def _archive(tmp_path, months=("2026-06", "2026-07", "2026-08")):
    root = tmp_path / "arch"
    root.mkdir()
    for month in months:
        db = store.connect(str(root / ("series-%s.sqlite3" % month)))
        try:
            store.pin_grid(db, 7200, 60, "")
            store.write_run(db, cluster="", step=60, job=store.Job(
                jobid_raw=1, run_start=AUGUST, jobid="1", state="COMPLETED",
                partition="kempner", started_at=AUGUST, ended_at=AUGUST + 600))
        finally:
            db.close()
    return root


def test_every_store_command_closes_every_connection_it_opens(tmp_path, cluster, opened,
                                                              capsys):
    root = _archive(tmp_path)
    parts = tmp_path / "parts"
    commands = [
        ["collect", "--store", str(root), "--month", "2026-08"],
        ["collect", "--store", str(root), "--since", "auto", "--dry-run"],
        ["collect", "--store", str(root), "--month", "2026-08", "--slice", "1",
         "--out", str(parts / "01-2026-08-1.sqlite3")],
        ["status", "--store", str(root)],
        ["refresh-identity", "--store", str(root), "--month", "2026-08"],
        ["refresh-identity", "--store", str(root), "--month", "2026-08", "--dry-run"],
        ["backup", "--store", str(root)],
    ]
    for argv in commands:
        del opened[:]
        assert cli.main(argv) == 0, argv
        assert opened, "%s opened nothing, so this test proves nothing" % argv
        assert _left_open(opened) == [], "%s left connections open" % argv
    (parts / "01-2026-08-1.sqlite3.done").write_text("")
    del opened[:]
    assert cli.main(["merge", "--parts", str(parts), "--into", str(root)]) == 0
    assert opened and _left_open(opened) == []


def test_a_merge_that_fails_closes_its_connections(tmp_path, opened, capsys):
    root = _archive(tmp_path, months=("2026-08",))
    parts = tmp_path / "parts"
    parts.mkdir()
    part = parts / "01-2026-08-1.sqlite3"
    db = store.connect(str(part))
    try:
        store.pin_grid(db, 3600, 30, "")
        store.write_run(db, cluster="", step=30, job=store.Job(
            jobid_raw=2, run_start=AUGUST, jobid="2", state="COMPLETED",
            started_at=AUGUST, ended_at=AUGUST + 600))
    finally:
        db.close()
    (parts / (part.name + cli.DONE_SUFFIX)).write_text("")
    del opened[:]
    assert cli.main(["merge", "--parts", str(parts), "--into", str(root)]) == 1
    assert "built on window=3600s" in capsys.readouterr().err
    assert opened and _left_open(opened) == []


def test_a_connection_that_fails_to_set_up_is_closed(tmp_path, opened):
    junk = tmp_path / "series-2026-08.sqlite3"
    junk.write_bytes(b"this is not a database" * 256)
    with pytest.raises(sqlite3.DatabaseError):
        store.connect(str(junk))
    assert len(opened) == 1 and _left_open(opened) == []


def test_the_store_reader_closes_each_shard_it_reads(tmp_path, opened):
    root = _archive(tmp_path)
    reader = store_worker.Reader(str(root), None, "")
    del opened[:]
    for _again in range(5):
        reader.look_many([(1, AUGUST), (2, AUGUST)])
        path = str(root / "series-2026-08.sqlite3")
        reader.figures(path, 1, AUGUST)
        reader.samples(path, 1, AUGUST, AUGUST, 60, {}, {})
    assert len(opened) >= 25
    assert _left_open(opened) == []
    assert store.months_in(str(root / "series-2026-08.sqlite3")) == {"2026-08"}
    assert _left_open(opened) == []
