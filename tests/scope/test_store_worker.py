import math
import os
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

from sgpu import _bounded
from sgpu.scope import store, store_worker

STEP = 60
START = 1_787_477_443
LATER = START + 3600


def _job(raw, start=START, steps=3):
    return store.Job(jobid_raw=raw, run_start=start, jobid=str(raw), state="COMPLETED",
                     partition="kempner", user="alice", account="lab",
                     gpu_model="NVIDIA H200", gpus_alloc=1, nodes=1,
                     started_at=start, ended_at=start + steps * STEP,
                     elapsed_s=steps * STEP)


def _gpu(raw, metric, values, start=START):
    return store.Fragment(jobid_raw=raw, run_start=start, level="gpu", unit="GPU-a",
                          metric=metric, first_stamp=start, values=values)


def _host(raw, metric, values, start=START):
    return store.Fragment(jobid_raw=raw, run_start=start, level="host", unit="n1",
                          metric=metric, first_stamp=start, values=values)


def _shard(path, runs):
    with closing(store.connect(str(path))) as db, db:
        store.pin_grid(db, 7200, STEP, "")
        for job, fragments, figures, complete in runs:
            store.write_run(
                db, cluster="", job=job, step=STEP,
                cards=[store.Card(job.jobid_raw, job.run_start, "GPU-a", "n1", "0",
                                  "NVIDIA H200")],
                fragments=fragments, figures=figures, complete=complete)
        store.mark_window(
            db, cluster="", window_start=(START // 7200) * 7200, window_seconds=7200,
            step=STEP, metrics=("smact", "tensor", "cpu"), partitions=("kempner",),
            status="complete", counters={}, presence="bare")
    return str(path)


def _requeued(tmp_path):
    return _shard(tmp_path / "series-2026-08.sqlite3", [
        (_job(41), [_gpu(41, "smact", [1.0, 2.0])],
         [store.Figure("job", "", "smact", 1.5)], True),
        (_job(41, start=LATER), [_gpu(41, "tensor", [5.0, 6.0, 7.0], start=LATER)],
         [store.Figure("job", "", "tensor", 6.0), store.Figure("gpu", "n1/0", "tensor", 6.0)],
         True),
    ])


def _reader(root):
    return store_worker.Reader(str(root), nolock=True, cluster="")


def _failing_connections(monkeypatch, count, exc):
    original = store.connect
    opened = []

    class Connection:
        def __init__(self, db):
            self.db = db
            self.first = True

        def execute(self, *args, **kwargs):
            if self.first:
                self.first = False
                raise exc
            return self.db.execute(*args, **kwargs)

        def close(self):
            self.db.close()

    def connect(*args, **kwargs):
        db = original(*args, **kwargs)
        opened.append(args[0])
        return Connection(db) if len(opened) <= count else db

    monkeypatch.setattr(store_worker.store, "connect", connect)
    return opened


@pytest.mark.parametrize("count", [1, 2])
def test_look_many_reopens_a_stale_replica_once(tmp_path, monkeypatch, count):
    path = _shard(tmp_path / "series-2026-08.sqlite3", [
        (_job(41), [_gpu(41, "smact", [1.0, 2.0])],
         [store.Figure("job", "", "smact", 1.5)], True)])
    key = (41, START)
    expected = _reader(tmp_path).look_many([key])[key]
    opened = _failing_connections(monkeypatch, count, sqlite3.OperationalError("disk I/O error"))
    held, paths, empty = _reader(tmp_path).look_many([key])[key]
    if count == 1:
        assert held is not None
        assert [getattr(held, field) for field in held.__slots__] == [
            getattr(expected[0], field) for field in held.__slots__]
        assert (paths, empty) == expected[1:]
    else:
        assert (held, paths, empty) == (None, [], False)
    assert opened == [path, path]


@pytest.mark.parametrize("exc", [
    sqlite3.OperationalError("database is locked"),
    sqlite3.DatabaseError("database disk image is malformed"),
])
def test_look_many_does_not_retry_other_errors(tmp_path, monkeypatch, exc):
    path = _shard(tmp_path / "series-2026-08.sqlite3", [
        (_job(41), [_gpu(41, "smact", [1.0])], [], True)])
    opened = _failing_connections(monkeypatch, 1, exc)
    assert _reader(tmp_path).look_many([(41, START)])[(41, START)] == (None, [], False)
    assert opened == [path]


@pytest.mark.parametrize("method", ["figures", "samples"])
@pytest.mark.parametrize("count", [1, 2])
def test_replica_rows_are_retried_once(tmp_path, monkeypatch, method, count):
    path = _shard(tmp_path / "series-2026-08.sqlite3", [
        (_job(41), [_gpu(41, "smact", [1.0, 2.0]), _host(41, "cpu", [50.0, 60.0])],
         [store.Figure("job", "", "smact", 1.5)], True)])
    args = (path, 41, START)
    if method == "samples":
        args += (START, STEP, {"smact": "SM_ACT%"}, {"cpu": "CPU%"})
    expected = getattr(_reader(tmp_path), method)(*args)
    opened = _failing_connections(monkeypatch, count, sqlite3.OperationalError("disk I/O error"))
    if count == 1:
        assert getattr(_reader(tmp_path), method)(*args) == expected
    else:
        with pytest.raises(sqlite3.OperationalError, match="disk I/O error"):
            getattr(_reader(tmp_path), method)(*args)
    assert opened == [path, path]


def test_a_directory_named_like_a_shard_is_not_opened(tmp_path):
    (tmp_path / "series-2026-09.sqlite3").mkdir()
    _shard(tmp_path / "series-2026-08.sqlite3",
           [(_job(41), [_gpu(41, "smact", [1.0, 2.0])], [], True)])
    held, opened, empty = _reader(tmp_path).look(41, START)
    assert held is not None and empty is False
    assert [os.path.basename(p) for p in opened] == ["series-2026-08.sqlite3"]


def test_a_run_whose_collection_never_completed_is_not_held(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3",
           [(_job(41), [_gpu(41, "smact", [1.0])], [], False)])
    assert _reader(tmp_path).look(41, START) == (None, [], False)


def test_a_requeued_job_answers_for_the_run_that_was_asked_about(tmp_path):
    _requeued(tmp_path)
    held, _opened, _empty = _reader(tmp_path).look(41, LATER)
    assert (held.jobid_raw, held.run_start) == (41, LATER)
    assert (held.first_stamp, held.last_stamp) == (LATER, LATER + 2 * STEP)
    assert held.metrics == {"tensor"}
    assert held.figures == {"tensor"}


def test_figures_are_the_stored_rows_of_that_run_only(tmp_path):
    path = _requeued(tmp_path)
    rows = _reader(tmp_path).figures(path, 41, LATER)
    assert sorted(rows) == [("gpu", "n1/0", "tensor", 6.0), ("job", "", "tensor", 6.0)]
    assert _reader(tmp_path).figures(path, 41, START) == [("job", "", "smact", 1.5)]


@pytest.mark.parametrize("mean,peak", [("temp", "tempmax"), ("temp_nvml", "tempmax_nvml")])
@pytest.mark.parametrize("stored_peak", [None, 80.0])
def test_archived_temperature_max_answers_peak(tmp_path, mean, peak, stored_peak):
    from sgpu.scope import dcgm, sources
    figures = [store.Figure("job", "", mean, 60.0),
               store.Figure("gpu", "n1/0", mean, 60.0),
               store.Figure("node", "missing", mean, 50.0)]
    if stored_peak is not None:
        figures.append(store.Figure("job", "", peak, stored_peak))
    path = _shard(tmp_path / "series-2026-08.sqlite3", [
        (_job(41), [_gpu(41, mean, [55.0, 65.0])], figures, True)])
    reader = _reader(tmp_path)
    rows = reader.figures(path, 41, START)
    assert sorted(row for row in rows if row[2] == peak) == [
        ("gpu", "n1/0", peak, 65.0),
        ("job", "", peak, 65.0 if stored_peak is None else stored_peak)]
    held, _, _ = reader.look(41, START)
    assert peak in held.asked
    backend = sources.StoreBackend([str(tmp_path)], nolock=True)
    backend._sites[0].client = type("Client", (), {
        "ask": lambda self, op, *args: (True, getattr(reader, op)(*args))})()
    record = SimpleNamespace(jobid_raw=41, start=START, jobid="41")
    summary = backend.summary([record], [dcgm.spec_named(peak)])
    assert summary["41"].overall == {"TEMPmax_C": 65.0 if stored_peak is None else stored_peak}
    assert summary["41"].per_gpu == {("n1", "0"): {"TEMPmax_C": 65.0}}


def test_old_shard_without_max_has_no_peak(tmp_path):
    path = _shard(tmp_path / "series-2026-08.sqlite3", [
        (_job(41), [_gpu(41, "temp", [55.0, 65.0])],
         [store.Figure("job", "", "temp", 60.0)], True)])
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("ALTER TABLE job_metrics DROP COLUMN max")
    assert _reader(tmp_path).figures(path, 41, START) == [("job", "", "temp", 60.0)]


@pytest.mark.parametrize("version", [1, 2, None])
def test_reads_correct_units_and_omit_missing_temperature_samples(tmp_path, version):
    path = _shard(tmp_path / "series-2026-08.sqlite3", [
        (_job(41), [_gpu(41, "nvlink", [10.0, 20.0]),
                   _gpu(41, "memtemp", [0.0, 61.0]),
                   _host(41, "nvlink", [10.0, 20.0]),
                   _host(41, "memtemp", [0.0, 61.0])],
         [store.Figure("job", "", "nvlink", 10.0),
          store.Figure("job", "", "memtemp", 30.5),
          store.Figure("gpu", "n1/0", "memtemp", 0.0)], True)])
    with closing(sqlite3.connect(path)) as db, db:
        for table in ("gpu_scrapes", "host_scrapes", "job_metrics"):
            if version is None:
                db.execute("ALTER TABLE %s DROP COLUMN units_version" % table)
            else:
                db.execute("UPDATE %s SET units_version = ?" % table, (version,))
    reader = _reader(tmp_path)
    factor = 1.0 if version == 2 else 1073.741824
    assert sorted(reader.figures(path, 41, START)) == [
        ("gpu", "n1/0", "memtemp", None), ("job", "", "memtemp", 30.5),
        ("job", "", "nvlink", 10.0 * factor)]
    _cards, gpu, host = reader.samples(
        path, 41, START, START, STEP, {"nvlink": "NVLINK_MBs", "memtemp": "MEMTEMP_C"},
        {"nvlink": "NVLINK_MBs", "memtemp": "MEMTEMP_C"})
    expected = {START: {"NVLINK_MBs": 10.0 * factor},
                START + STEP: {"NVLINK_MBs": 20.0 * factor, "MEMTEMP_C": 61.0}}
    assert gpu == {"GPU-a": expected}
    assert host == {"n1": expected}
    with closing(sqlite3.connect(path)) as db:
        for table in ("gpu_scrapes", "host_scrapes", "job_metrics"):
            assert ("units_version" in {row[1] for row in db.execute("PRAGMA table_info(%s)" % table)}) == (
                version is not None)
        assert db.execute("SELECT value FROM job_metrics WHERE metric = 'nvlink'").fetchone() == (10.0,)


def test_samples_rebuild_stamps_and_drop_gaps_and_samples_before_the_window(tmp_path):
    path = _shard(tmp_path / "series-2026-08.sqlite3", [(_job(41), [
        _gpu(41, "smact", [1.0, math.nan, 3.0, 4.0]),
        _gpu(41, "tensor", [9.0, 9.0, 9.0, 9.0]),
        _host(41, "cpu", [50.0, 60.0, 70.0, 80.0])], [], True)])
    cards, gpu, host = _reader(tmp_path).samples(
        path, 41, START, START + STEP, STEP, {"smact": "SM_ACT%"}, {"cpu": "CPU%"})
    assert cards == {"GPU-a": ("n1", "0", "NVIDIA H200")}
    assert gpu == {"GPU-a": {START + 2 * STEP: {"SM_ACT%": 3.0},
                             START + 3 * STEP: {"SM_ACT%": 4.0}}}
    assert host == {"n1": {START + STEP: {"CPU%": 60.0},
                           START + 2 * STEP: {"CPU%": 70.0},
                           START + 3 * STEP: {"CPU%": 80.0}}}


@pytest.mark.parametrize("mean,peak", [("temp", "tempmax"), ("temp_nvml", "tempmax_nvml")])
@pytest.mark.parametrize("with_mean", [True, False])
def test_an_archived_peak_series_repeats_the_mean_series(tmp_path, mean, peak, with_mean):
    path = _shard(tmp_path / "series-2026-08.sqlite3", [
        (_job(41), [_gpu(41, mean, [55.0, 65.0])], [], True)])
    keys = {peak: "TEMPmax_C"}
    if with_mean:
        keys[mean] = "TEMP_C"
    _cards, gpu, _host = _reader(tmp_path).samples(path, 41, START, START, STEP, keys, {})
    expected = [{"TEMPmax_C": 55.0}, {"TEMPmax_C": 65.0}]
    if with_mean:
        expected = [dict(one, TEMP_C=one["TEMPmax_C"]) for one in expected]
    assert gpu == {"GPU-a": {START: expected[0], START + STEP: expected[1]}}


def test_a_series_stored_on_another_step_is_refused_not_relabeled(tmp_path):
    path = _shard(tmp_path / "series-2026-08.sqlite3", [(_job(41), [
        _gpu(41, "smact", [1.0, 2.0, 3.0])], [], True)])
    db = sqlite3.connect(path)
    try:
        db.execute("UPDATE gpu_scrapes SET step = ?, last_stamp = first_stamp + ?",
                   (2 * STEP, 4 * STEP))
        db.commit()
    finally:
        db.close()
    reader = _reader(tmp_path)
    assert reader.samples(path, 41, START, START, STEP, {"smact": "SM_ACT%"}, {}) is None
    _cards, gpu, _host = reader.samples(path, 41, START, START, 2 * STEP,
                                        {"smact": "SM_ACT%"}, {})
    assert sorted(gpu["GPU-a"]) == [START, START + 2 * STEP, START + 4 * STEP]


@pytest.mark.parametrize("length,encoding", [(3, "f8"), (200, "f8z")])
def test_a_value_beyond_the_4_byte_range_is_stored_and_read_back_exactly(tmp_path, length,
                                                                         encoding):
    values = [1.5] * length
    values[1], values[-1] = 1e39, -2.5e40
    path = _shard(tmp_path / "series-2026-08.sqlite3",
                  [(_job(41, steps=length), [_gpu(41, "smact", values)], [], True)])
    with closing(store.connect(path, read_only=True)) as db, db:
        assert db.execute("SELECT encoding FROM gpu_scrapes").fetchone()[0] == encoding
    _cards, gpu, _host = _reader(tmp_path).samples(path, 41, START, START, STEP,
                                                    {"smact": "SM_ACT%"}, {})
    assert [gpu["GPU-a"][START + i * STEP]["SM_ACT%"] for i in range(length)] == values


def test_a_series_whose_samples_were_dropped_is_skipped_not_misread(tmp_path):
    path = _shard(tmp_path / "series-2026-08.sqlite3", [(_job(41), [
        _gpu(41, "smact", [1.0, 2.0]), _gpu(41, "power", [300.0, 310.0])], [], True)])
    db = sqlite3.connect(path)
    try:
        db.execute("UPDATE gpu_scrapes SET encoding = 'gone', series = X'' "
                   "WHERE metric = 'smact'")
        db.commit()
    finally:
        db.close()
    _cards, gpu, _host = _reader(tmp_path).samples(
        path, 41, START, START, STEP, {"smact": "SM_ACT%", "power": "POWER_W"}, {})
    assert gpu == {"GPU-a": {START: {"POWER_W": 300.0}, START + STEP: {"POWER_W": 310.0}}}


def test_the_worker_answers_lookups_and_reads_over_its_pipe(tmp_path):
    path = _shard(tmp_path / "series-2026-08.sqlite3", [
        (_job(41), [_gpu(41, "smact", [1.0, 2.0])],
         [store.Figure("job", "", "smact", 1.5)], True)])
    client = _bounded.Client("sgpu.scope.store_worker", timeout=30,
                             setup=(str(tmp_path), True, ""))
    try:
        ok, answers = client.ask("look_many", [(41, START), (99, START)])
        assert ok and answers[(99, START)] == (None, [], False)
        held, opened, empty = answers[(41, START)]
        assert type(held) is store_worker.Held
        assert held.path == path and opened == [path] and empty is False
        assert client.ask("figures", path, 41, START) == (True, [("job", "", "smact", 1.5)])
        ok, (cards, gpu, host) = client.ask("samples", path, 41, START, START, STEP,
                                            {"smact": "SM_ACT%"}, {})
        assert ok and host == {}
        assert gpu == {"GPU-a": {START: {"SM_ACT%": 1.0}, START + STEP: {"SM_ACT%": 2.0}}}
    finally:
        client.close()
    assert not client.dead


def test_a_worker_asked_before_setup_refuses_and_stays_usable(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3",
           [(_job(41), [_gpu(41, "smact", [1.0, 2.0])], [], True)])
    client = _bounded.Client("sgpu.scope.store_worker", timeout=30)
    try:
        ok, why = client.ask("look", 41, START)
        assert not ok and "asked 'look' before setup" in why
        assert not client.dead
        assert client.ask("setup", str(tmp_path), True, "") == (True, None)
        ok, (held, _opened, _empty) = client.ask("look", 41, START)
        assert ok and (held.jobid_raw, held.run_start) == (41, START)
    finally:
        client.close()
