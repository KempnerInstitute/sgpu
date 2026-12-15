import math
import os
import pathlib
import sqlite3
import struct
import subprocess
import sys
import textwrap
from contextlib import closing

import pytest

from sgpu.scope import store
from tests import child_env
from tests.digits import spelled, year_spelled


def test_a_series_survives_the_round_trip():
    values = [0.0, 12.5, 99.9, 100.0]
    tag, blob = store.encode(values)
    assert store.decode(tag, blob, len(values)) == pytest.approx(values, abs=1e-4)


def test_a_gap_stays_a_gap_and_a_measured_zero_stays_zero():
    tag, blob = store.encode([0.0, float("nan"), 5.5])
    out = store.decode(tag, blob, 3)
    assert out[0] == 0.0
    assert math.isnan(out[1])
    assert out[2] == pytest.approx(5.5)


def test_a_long_series_is_compressed_and_a_short_one_is_not():
    short_tag, _ = store.encode([1.0] * 4)
    long_tag, long_blob = store.encode([1.0] * 4096)
    assert short_tag == "f4"
    assert long_tag == "f4z"
    assert len(long_blob) < 4096 * 4


def test_a_counter_metric_is_stored_wide():
    big = 1_234_567_890_123.0
    tag, blob = store.encode([big], wide=True)
    assert tag == "f8"
    assert store.decode(tag, blob, 1)[0] == big
    narrow_tag, narrow_blob = store.encode([big])
    assert store.decode(narrow_tag, narrow_blob, 1)[0] != big


def test_a_value_beyond_the_4_byte_range_moves_its_series_to_8_bytes():
    tag, blob = store.encode([1.0, 1e39, -1e40])
    assert tag == "f8"
    assert store.decode(tag, blob, 3) == [1.0, 1e39, -1e40]
    long_tag, long_blob = store.encode([2.0] * 4095 + [1e39])
    assert long_tag == "f8z"
    assert store.decode(long_tag, long_blob, 4096)[-1] == 1e39
    assert store.encode([1.0, 3.0e38])[0] == "f4", "a value 4 bytes can hold moved the series"


def test_the_encoding_is_byte_identical_across_calls():
    values = [float(i % 7) for i in range(4096)]
    assert store.encode(values)[1] == store.encode(values)[1]


def test_the_byte_order_is_pinned_not_native():
    _tag, blob = store.encode([1.0, 2.0])
    assert blob == struct.pack("<2f", 1.0, 2.0)


def test_an_empty_series_is_encodable():
    tag, blob = store.encode([])
    assert store.decode(tag, blob, 0) == []


def test_a_blob_that_disagrees_with_its_row_is_refused():
    tag, blob = store.encode([1.0, 2.0])
    with pytest.raises(store.StoreError):
        store.decode(tag, blob, 3)


def test_a_pruned_series_reads_as_pruned_not_as_absent():
    assert store.decode("gone", None, 5) is None


def test_connecting_creates_the_schema_and_doing_it_twice_is_a_no_op(tmp_path):
    path = str(tmp_path / "series.sqlite3")
    with closing(store.connect(path)) as db, db:
        tables = {r[0] for r in db.execute(
            "select name from sqlite_master where type='table'")}
    assert {"store_meta", "scrape_windows", "archived_jobs", "archived_gpus",
            "gpu_scrapes", "archived_metrics"} <= tables
    with closing(store.connect(path)) as db, db:
        assert db.execute("select count(*) from gpu_scrapes").fetchone()[0] == 0


def test_a_store_written_before_a_column_existed_gains_it(tmp_path):
    path = str(tmp_path / "series.sqlite3")
    store.connect(path).close()
    db = sqlite3.connect(path)
    db.execute("ALTER TABLE scrape_windows DROP COLUMN presence")
    db.commit()
    db.close()
    with closing(store.connect(path)) as db, db:
        cols = {r[1] for r in db.execute("PRAGMA table_info(scrape_windows)")}
    assert "presence" in cols


def test_the_grid_is_pinned_on_the_first_write(tmp_path):
    path = str(tmp_path / "series.sqlite3")
    with closing(store.connect(path)) as db, db:
        store.pin_grid(db, window_seconds=7200, step=60, cluster="odyssey")
        assert store.grid_of(db) == (7200, 60, "odyssey")


def test_a_changed_grid_is_refused_rather_than_absorbed(tmp_path):
    path = str(tmp_path / "series.sqlite3")
    with closing(store.connect(path)) as db, db:
        store.pin_grid(db, window_seconds=7200, step=60, cluster="odyssey")
        with pytest.raises(store.StoreError) as exc:
            store.pin_grid(db, window_seconds=43200, step=60, cluster="odyssey")
    assert "7200" in str(exc.value) and "43200" in str(exc.value)


def test_re_pinning_the_same_grid_is_fine(tmp_path):
    path = str(tmp_path / "series.sqlite3")
    with closing(store.connect(path)) as db, db:
        store.pin_grid(db, window_seconds=7200, step=60, cluster="odyssey")
        store.pin_grid(db, window_seconds=7200, step=60, cluster="odyssey")
        assert store.grid_of(db) == (7200, 60, "odyssey")


def test_the_locking_decision_comes_from_the_one_shared_rule(monkeypatch):
    monkeypatch.delenv(store.NOLOCK_ENV, raising=False)
    monkeypatch.setenv("SGPU_NOLOCK_PATHS", "/scratch")
    assert store.needs_nolock("/scratch/x/series.sqlite3") is True
    assert store.needs_nolock("/archive/x/series.sqlite3") is False


def test_the_environment_can_force_the_locking_decision_either_way(monkeypatch):
    monkeypatch.setenv(store.NOLOCK_ENV, "1")
    assert store.needs_nolock("/n/holylfs06/x/series.sqlite3") is True
    monkeypatch.setenv(store.NOLOCK_ENV, "0")
    monkeypatch.setenv("SGPU_NOLOCK_PATHS", "/scratch")
    assert store.needs_nolock("/scratch/x/series.sqlite3") is False


def test_host_series_have_a_table_of_their_own(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        cols = {r[1] for r in db.execute("PRAGMA table_info(host_scrapes)")}
    assert {"cluster", "jobid_raw", "run_start", "node", "metric"} <= cols
    assert "window_start" not in cols, "a fragment is a whole run, not a window of one"
    assert "uuid" not in cols


def test_the_roll_up_keeps_the_weight_not_just_the_mean(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        cols = {r[1] for r in db.execute("PRAGMA table_info(job_metrics)")}
    assert {"total", "samples"} <= cols
    assert {"min", "max"} <= cols
    assert {"value_first", "value_last"} <= cols
    assert "mean" not in cols, "a stored mean is the one thing that cannot be re-pooled"


def test_the_roll_up_carries_when_the_job_ended_so_it_can_be_range_scanned(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        cols = {r[1] for r in db.execute("PRAGMA table_info(job_metrics)")}
        indexes = {r[1] for r in db.execute("PRAGMA index_list(job_metrics)")}
    assert "ended_at" in cols
    assert any("ended" in name for name in indexes), sorted(indexes)


def test_the_roll_up_spans_both_levels(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        cols = {r[1] for r in db.execute("PRAGMA table_info(job_metrics)")}
        db.execute("INSERT INTO job_metrics (cluster, jobid_raw, run_start, level, unit,"
                   " metric, ended_at, samples, total) VALUES "
                   "('c', 1, 8, 'gpu', 'GPU-a', 'smact', 9, 5, 250.0)")
        db.execute("INSERT INTO job_metrics (cluster, jobid_raw, run_start, level, unit,"
                   " metric, ended_at, samples, total) VALUES "
                   "('c', 1, 8, 'host', 'n1', 'cpu', 9, 5, 90.0)")
        assert db.execute("select count(*) from job_metrics").fetchone()[0] == 2
    assert {"level", "unit"} <= cols


def test_a_level_the_schema_does_not_know_is_refused(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("INSERT INTO job_metrics (cluster, jobid_raw, run_start, level,"
                       " unit, metric, ended_at) VALUES "
                       "('c', 1, 8, 'cabinet', 'x', 'm', 9)")


def test_an_archived_window_says_where_its_rows_went(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        cols = {r[1] for r in db.execute("PRAGMA table_info(scrape_windows)")}
    assert "archived_to" in cols


def test_folding_ignores_the_gaps_but_counts_what_arrived():
    got = store.fold([2.0, float("nan"), 4.0, float("nan")])
    assert got.arrived == 2
    assert got.total == pytest.approx(6.0)
    assert got.minimum == pytest.approx(2.0) and got.maximum == pytest.approx(4.0)
    assert got.first == pytest.approx(2.0) and got.last == pytest.approx(4.0)


def test_folding_an_all_gap_fragment_yields_no_figures_rather_than_zeros():
    got = store.fold([float("nan")] * 5)
    assert got.arrived == 0
    assert got.total is None and got.minimum is None and got.maximum is None
    assert got.first is None and got.last is None


def test_first_and_last_are_the_edges_that_arrived_not_the_edges_of_the_window():
    got = store.fold([float("nan"), 10.0, 20.0, float("nan")])
    assert got.first == pytest.approx(10.0) and got.last == pytest.approx(20.0)


def _job(jobid_raw=41, ended_at=1_001_400, state="COMPLETED", run_start=993_600):
    return store.Job(jobid_raw=jobid_raw, run_start=run_start, jobid=str(jobid_raw),
                     state=state, partition="kempner", user="alice", account="lab",
                     gpu_model="NVIDIA H100", gpus_alloc=1, nodes=1,
                     started_at=run_start, ended_at=ended_at, elapsed_s=600)


def _frag(unit="GPU-a", metric="smact", first=993_600, values=None, level="gpu",
          jobid_raw=41, run_start=993_600):
    values = [50.0, 60.0, float("nan")] if values is None else values
    return store.Fragment(jobid_raw=jobid_raw, run_start=run_start, level=level, unit=unit,
                          metric=metric, first_stamp=first, values=values)


def _run_write(db, job=None, frags=None, figures=(), step=60, complete=True, series=True):
    job = job if job is not None else _job()
    return store.write_run(
        db, cluster="odyssey", job=job, step=step, series=series,
        cards=[store.Card(jobid_raw=job.jobid_raw, run_start=job.run_start, uuid="GPU-a",
                          node="n1", minor="0", model="NVIDIA H100", mig=False)],
        fragments=[_frag()] if frags is None else frags,
        figures=figures, complete=complete)


@pytest.mark.parametrize("mean,peak", [("temp", "tempmax"), ("temp_nvml", "tempmax_nvml")])
@pytest.mark.parametrize("recorded", [True, False])
def test_mean_temperature_proves_peak(mean, peak, recorded):
    listed = ",".join(store.scoped_metrics((mean,), ())) if recorded else None
    gpu, host = store.proven_metrics(listed, () if recorded else {mean}, ())
    assert peak in gpu
    assert not host
    assert peak not in store.proven_metrics(None, {"smact"}, ())[0]


def test_stored_mean_temperature_covers_peak_request(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        store.write_run(db, cluster="odyssey", step=60, job=_job(),
                        cards=[store.Card(41, 993_600, "GPU-a", "n1")],
                        fragments=[_frag(metric="temp")],
                        metrics=store.scoped_metrics(("temp",), ()))
        assert store.covered_runs(db, "odyssey", [(41, 993_600)], ("tempmax",), ()) == {
            (41, 993_600)}


@pytest.mark.parametrize("metric,value,version,expected", [
    ("nvlink", 10.0, 1, 10737.41824),
    ("nvlink", 10.0, 2, 10.0),
    ("memtemp", 0.0, 2, None),
    ("memtemp", 0.0, 1, None),
    ("memtemp", 61.0, 1, 61.0),
    ("temp", 0.0, 1, 0.0),
    ("nvlink", None, 1, None),
])
def test_values_are_corrected_by_units_version(metric, value, version, expected):
    value = store.corrected(metric, value, version)
    if expected is None:
        assert value is None
    else:
        assert value == pytest.approx(expected)


@pytest.mark.parametrize("metric", ["nvlink", "memtemp", "temp"])
@pytest.mark.parametrize("version", [1, 2])
def test_units_correction_preserves_nan(metric, version):
    assert math.isnan(store.corrected(metric, math.nan, version))


def _units_rows(db):
    _run_write(db, frags=[_frag(metric="nvlink", values=[10.0]),
                          _frag(level="host", unit="n1", metric="cpu", values=[50.0])],
               figures=[store.Figure("job", "", "nvlink", 10.0)])


def test_new_rows_record_the_collectors_units_version(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        for table in ("gpu_scrapes", "host_scrapes", "job_metrics"):
            assert "units_version" in {row[1] for row in db.execute("PRAGMA table_info(%s)" % table)}
        _units_rows(db)
        for table in ("gpu_scrapes", "host_scrapes", "job_metrics"):
            assert db.execute("SELECT units_version FROM %s" % table).fetchall() == [(2,)]


def test_an_expired_collection_keeps_the_units_version_of_earlier_rows(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        _units_rows(db)
        for table in ("gpu_scrapes", "host_scrapes", "job_metrics"):
            db.execute("UPDATE %s SET units_version = 1" % table)
        assert store.write_empty(db, "odyssey", _job(), held=False).outcome == store.KEPT
        for table in ("gpu_scrapes", "host_scrapes", "job_metrics"):
            assert db.execute("SELECT units_version FROM %s" % table).fetchall() == [(1,)]


def test_old_rows_gain_units_version_one_without_changing_values(tmp_path):
    path = str(tmp_path / "old.sqlite3")
    schema = "\n".join(line for line in store.schema_sql().splitlines()
                       if not line.strip().startswith("units_version "))
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(schema)
        for table, unit_column, unit in (("gpu_scrapes", "uuid", "GPU-a"),
                                         ("host_scrapes", "node", "n1")):
            db.execute(
                "INSERT INTO %s (cluster, jobid_raw, run_start, %s, metric, step, first_stamp, "
                "last_stamp, expected, arrived, encoding, series, sum) "
                "VALUES ('odyssey', 41, 993600, ?, 'nvlink', 60, 993600, 993600, 1, 1, 'f4', ?, 10)"
                % (table, unit_column), (unit, store.encode([10.0])[1]))
        db.execute("INSERT INTO job_metrics (cluster, jobid_raw, run_start, level, unit, metric, value) "
                   "VALUES ('odyssey', 41, 993600, 'job', '', 'nvlink', 10)")
    with closing(store.connect(path)) as db, db:
        for table in ("gpu_scrapes", "host_scrapes", "job_metrics"):
            value = "value" if table == "job_metrics" else "sum"
            assert db.execute("SELECT units_version, %s FROM %s" % (value, table)).fetchall() == [(1, 10.0)]


@pytest.mark.parametrize("old", [False, True])
def test_merge_preserves_units_versions_and_defaults_old_parts_to_one(tmp_path, old):
    from sgpu.scope.store_worker import Reader

    part = str(tmp_path / "part.sqlite3")
    shard = str(tmp_path / "shard.sqlite3")
    with closing(store.connect(part)) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        _units_rows(db)
        if old:
            for table in ("gpu_scrapes", "host_scrapes", "job_metrics"):
                db.execute("ALTER TABLE %s DROP COLUMN units_version" % table)
    with closing(store.connect(shard)) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        _units_rows(db)
        store.merge_into(db, part)
        for table in ("gpu_scrapes", "host_scrapes", "job_metrics"):
            assert db.execute("SELECT units_version FROM %s" % table).fetchall() == [(1 if old else 2,)]
    reader = Reader(str(tmp_path), nolock=True, cluster="odyssey")
    expected = 10.0 * (1073.741824 if old else 1.0)
    assert reader.figures(shard, 41, 993_600) == [("job", "", "nvlink", expected)]
    _cards, gpu, host = reader.samples(
        shard, 41, 993_600, 993_600, 60, {"nvlink": "NVLINK_MBs"}, {"cpu": "CPU%"})
    assert gpu["GPU-a"][993_600]["NVLINK_MBs"] == expected
    assert host["n1"][993_600]["CPU%"] == 50.0
    with closing(sqlite3.connect(part)) as db:
        for table in ("gpu_scrapes", "host_scrapes", "job_metrics"):
            assert ("units_version" in {row[1] for row in db.execute("PRAGMA table_info(%s)" % table)}) != old


def test_a_run_writes_its_rows_and_marks_itself_collected(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        _run_write(db)
        assert db.execute("select count(*) from gpu_scrapes").fetchone()[0] == 1
        assert db.execute("select count(*) from archived_jobs").fetchone()[0] == 1
        assert db.execute("select collected_at from archived_jobs").fetchone()[0] != ""


def test_an_infinite_reading_is_stored_as_a_gap_and_does_not_arrive(tmp_path):
    inf = float("inf")
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        _run_write(db, frags=[_frag(values=[1.0, inf, -inf, float("nan"), 2.0])])
        row = db.execute("SELECT expected, arrived, sum, min, max, value_first, value_last, "
                         "encoding, series FROM gpu_scrapes").fetchone()
    assert row[:7] == (5, 2, 3.0, 1.0, 2.0, 1.0, 2.0)
    held = store.decode(row[7], row[8], 5)
    assert held[0] == 1.0 and held[4] == 2.0
    assert all(math.isnan(value) for value in held[1:4]), held


@pytest.mark.usefixtures("hermetic_config")
def test_a_host_count_keeps_empty_coverage_beside_a_site_series_of_its_name(tmp_path):
    from sgpu.scope import config as config_module
    from sgpu.scope import cpu
    from sgpu.store import collect
    site = tmp_path / "m.toml"
    site.write_text('[metrics.cgroup.cpus]\nquery = "cgroup_cpu_pressure"\nheader = "CPUS%"\n')
    config_module.set_config(config_module.load_config(str(site)))
    spec = cpu.spec_named("cpus")
    job = _job()
    fragments = collect.fragments_from_series(
        {"n1": {job.run_start + i * 60: {spec.header: 50.0} for i in range(3)}}, "host",
        job.jobid_raw, job.run_start, job.run_start, 60, job.run_start + 120,
        collect.header_keys((), [spec]))
    figures = collect.figures_from_summary({}, {}, {}, {"n1": {"cpus": 16, "total_memory": 64}},
                                           {})
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        _run_write(db, frags=fragments, figures=figures)
        held = db.execute("SELECT metric, arrived FROM host_scrapes").fetchall()
        rows = db.execute(
            "SELECT metric, value, samples, expected, total, min, max, value_first, value_last, "
            "first_stamp, last_stamp FROM job_metrics WHERE level = 'host' ORDER BY metric"
        ).fetchall()
    assert held == [("cpus", 3)], "the site series was not stored under its own name"
    empty = (0, 0, None, None, None, None, None, None, None)
    assert rows == [("cpus", 16.0) + empty, ("total_memory", 64.0) + empty], rows


def test_folding_counts_only_finite_readings():
    got = store.fold([float("inf"), 3.0, float("-inf")])
    assert (got.arrived, got.total, got.minimum, got.maximum) == (1, 3.0, 3.0, 3.0)


def test_a_run_whose_fetch_failed_keeps_its_identity_but_is_not_marked(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        _run_write(db, frags=[], complete=False)
        assert db.execute("select count(*) from archived_jobs").fetchone()[0] == 1
        assert db.execute("select collected_at from archived_jobs").fetchone()[0] == ""
        assert store.collected_runs(db, "odyssey", [(41, 993_600)]) == set()


def test_re_writing_a_run_rewrites_its_rows_and_adds_none(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        _run_write(db)
        before = db.execute("select count(*) from gpu_scrapes").fetchone()[0]
        _run_write(db)
        _run_write(db)
        assert db.execute("select count(*) from gpu_scrapes").fetchone()[0] == before


def test_collected_runs_is_the_skip_list(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        _run_write(db, job=_job(jobid_raw=41))
        _run_write(db, job=_job(jobid_raw=42), complete=False)
        got = store.collected_runs(db, "odyssey",
                                   [(41, 993_600), (42, 993_600), (43, 993_600)])
    assert got == {(41, 993_600)}


def test_a_run_is_skipped_only_when_its_list_or_its_samples_cover_what_is_asked_for(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        store.write_run(db, cluster="odyssey", step=60, job=_job(jobid_raw=41),
                        cards=[store.Card(41, 993_600, "GPU-a", "n1")], fragments=[_frag()],
                        metrics=store.scoped_metrics(("smact", "tensor"), ("cpu",)))
        _run_write(db, job=_job(jobid_raw=42), frags=[_frag(jobid_raw=42)])
        store.write_run(db, cluster="odyssey", step=60, job=_job(jobid_raw=43),
                        metrics=store.scoped_metrics(("smact",), ()))
        _run_write(db, job=_job(jobid_raw=44), complete=False)
        runs = [(raw, 993_600) for raw in (41, 42, 43, 44)]

        assert store.covered_runs(db, "odyssey", runs, ("smact", "tensor"), ("cpu",)) == {
            (41, 993_600), (43, 993_600)}
        assert store.covered_runs(db, "odyssey", runs, ("smact",), ()) == {
            (41, 993_600), (42, 993_600), (43, 993_600)}
        assert store.covered_runs(db, "odyssey", runs, ("smact", "power"), ()) == {
            (43, 993_600)}, "a run stored with no cards was not left alone"
        assert store.covered_runs(db, "odyssey", runs, ("smact",), ("cache",)) == {
            (43, 993_600)}


def test_a_fragment_records_the_span_it_was_asked_for_not_what_arrived(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        _run_write(db, frags=[_frag(values=[50.0, float("nan"), float("nan")])])
        row = db.execute("select expected, arrived, last_stamp from gpu_scrapes").fetchone()
        assert row[0] == 3 and row[1] == 1
        assert row[2] == 993_600 + 2 * 60


def test_a_runs_stamps_need_not_be_step_aligned(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        _run_write(db, frags=[_frag(first=993_654, values=[1.0, 2.0])])
        assert db.execute("select first_stamp from gpu_scrapes").fetchone()[0] == 993_654


def test_a_figure_is_stored_as_scope_computed_it_not_re_derived(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        _run_write(db, frags=[_frag(values=[10.0, 20.0])],
                   figures=[store.Figure("gpu", "n1/0", "smact", 77.5)])
        value, samples = db.execute(
            "select value, samples from job_metrics").fetchone()
    assert value == pytest.approx(77.5), "the stored figure was recomputed, not kept"
    assert samples == 2, "coverage still comes from the samples"


def test_a_figure_carries_the_coverage_that_stood_behind_it(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        _run_write(db, frags=[_frag(values=[10.0, float("nan"), 40.0])],
                   figures=[store.Figure("gpu", "n1/0", "smact", 25.0)])
        row = db.execute("select samples, expected, min, max, value_first, value_last "
                         "from job_metrics").fetchone()
    assert row[0] == 2 and row[1] == 3
    assert row[2] == pytest.approx(10.0) and row[3] == pytest.approx(40.0)
    assert row[4] == pytest.approx(10.0) and row[5] == pytest.approx(40.0)


def _three_cards(db, figures):
    store.write_run(
        db, cluster="odyssey", job=_job(), step=60,
        cards=[store.Card(41, 993_600, "GPU-a", "n1", "0"),
               store.Card(41, 993_600, "GPU-b", "n1", "1"),
               store.Card(41, 993_600, "GPU-c", "n2", "0")],
        fragments=[_frag(unit="GPU-a", values=[10.0, 20.0, 30.0]),
                   _frag(unit="GPU-b", values=[40.0, float("nan"), float("nan")]),
                   _frag(unit="GPU-c", values=[float("nan"), 90.0, float("nan")])],
        figures=figures)
    return {(r[0], r[1]): r[2:] for r in db.execute(
        "select level, unit, samples, expected, total, min, max from job_metrics")}


def test_a_gpu_figure_finds_its_card_by_node_and_minor_number(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        got = _three_cards(db, [store.Figure("gpu", "n1/1", "smact", 40.0),
                                store.Figure("gpu", "n2/0", "smact", 90.0)])
    assert got[("gpu", "n1/1")][:2] == (1, 3)
    assert got[("gpu", "n2/0")][:2] == (1, 3)
    assert got[("gpu", "n2/0")][3] == pytest.approx(90.0)


def test_a_node_figure_pools_the_cards_of_its_node_alone(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        got = _three_cards(db, [store.Figure("node", "n1", "smact", 25.0),
                                store.Figure("node", "n2", "smact", 90.0)])
    samples, expected, total, low, high = got[("node", "n1")]
    assert (samples, expected) == (4, 6)
    assert total == pytest.approx(100.0)
    assert low == pytest.approx(10.0) and high == pytest.approx(40.0)
    assert got[("node", "n2")][:2] == (1, 3)


def test_a_place_two_cards_share_is_not_given_either_cards_coverage(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        store.write_run(
            db, cluster="odyssey", job=_job(), step=60,
            cards=[store.Card(41, 993_600, "GPU-a", "n1", "0"),
                   store.Card(41, 993_600, "GPU-b", "n1", "0")],
            fragments=[_frag(unit="GPU-a", values=[10.0]), _frag(unit="GPU-b", values=[20.0])],
            figures=[store.Figure("gpu", "n1/0", "smact", 15.0)])
        row = db.execute("select value, samples, expected from job_metrics").fetchone()
    assert row == (15.0, 0, 0)


def test_a_job_level_figure_pools_the_coverage_of_its_cards(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        store.write_run(
            db, cluster="odyssey", job=_job(), step=60,
            cards=[store.Card(41, 993_600, "GPU-a", "n1"),
                   store.Card(41, 993_600, "GPU-b", "n1")],
            fragments=[_frag(unit="GPU-a", values=[10.0, 20.0]),
                       _frag(unit="GPU-b", values=[30.0, 40.0])],
            figures=[store.Figure("job", "", "smact", 25.0)])
        row = db.execute("select value, samples from job_metrics "
                         "where level = 'job'").fetchone()
    assert row[0] == pytest.approx(25.0) and row[1] == 4


def test_the_roll_up_covers_host_figures_too(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        _run_write(db, frags=[_frag(), _frag(unit="n1", metric="cpu", level="host")],
                   figures=[store.Figure("gpu", "GPU-a", "smact", 55.0),
                            store.Figure("host", "n1", "cpu", 12.0)])
        levels = {r[0] for r in db.execute("select level from job_metrics")}
    assert levels == {"gpu", "host"}


def test_a_window_records_what_the_pass_did(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        store.mark_window(db, cluster="odyssey", window_start=993_600, window_seconds=7200,
                          step=60, metrics=("smact",), partitions=("kempner",),
                          status="complete", presence="bare",
                          counters={"runs_found": 9, "runs_stored": 7,
                                    "runs_skipped": 1, "runs_failed": 1})
        row = db.execute("select runs_found, runs_stored, runs_skipped, runs_failed, "
                         "attempts from scrape_windows").fetchone()
    assert tuple(row) == (9, 7, 1, 1, 1)


def test_re_marking_a_window_advances_attempts_only(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        for _ in range(3):
            store.mark_window(db, cluster="odyssey", window_start=993_600,
                              window_seconds=7200, step=60, metrics=(), partitions=(),
                              status="complete", counters={}, presence="bare")
        assert db.execute("select count(*) from scrape_windows").fetchone()[0] == 1
        assert db.execute("select attempts from scrape_windows").fetchone()[0] == 3


def test_a_counter_with_no_column_is_refused_rather_than_dropped(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        with pytest.raises(store.StoreError) as caught:
            store.mark_window(db, cluster="odyssey", window_start=0, window_seconds=7200,
                              step=60, metrics=(), partitions=(), status="empty",
                              counters={"runs_found": 1, "wibble_points": 9},
                              presence="bare")
    assert "wibble_points" in str(caught.value)


def _stored(db, *jobs):
    store.pin_grid(db, 7200, 60, "odyssey")
    for job in jobs:
        store.write_run(db, cluster="odyssey", job=job, step=60)


def _some(jobid_raw, user="alice", partition="kempner", ended_at=1_000_000,
          state="COMPLETED"):
    return store.Job(jobid_raw=jobid_raw, run_start=ended_at - 600, jobid=str(jobid_raw),
                     state=state, partition=partition, user=user, account="lab",
                     gpus_alloc=1, nodes=1, started_at=ended_at - 600, ended_at=ended_at,
                     elapsed_s=600)


def test_selecting_by_user(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        _stored(db, _some(1, user="alice"), _some(2, user="bob"))
        got = store.select_jobs(db, "odyssey", user="alice")
    assert [j["jobid"] for j in got] == ["1"]


def test_selecting_by_partition(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        _stored(db, _some(1, partition="kempner_h100"), _some(2, partition="kempner"))
        got = store.select_jobs(db, "odyssey", partition="kempner_h100")
    assert [j["jobid"] for j in got] == ["1"]


def test_selecting_by_a_time_window(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        _stored(db, _some(1, ended_at=1_000_000), _some(2, ended_at=2_000_000))
        got = store.select_jobs(db, "odyssey", began=1_500_000, ended=2_500_000)
    assert [j["jobid"] for j in got] == ["2"]


def test_selecting_the_most_recent_n(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        _stored(db, *[_some(i, ended_at=1_000_000 + i * 60) for i in range(1, 6)])
        got = store.select_jobs(db, "odyssey", lastn=2)
    assert [j["jobid"] for j in got] == ["5", "4"], "newest first, like sacct's -N"


def test_selecting_named_job_ids(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        _stored(db, _some(1), _some(2), _some(3))
        got = store.select_jobs(db, "odyssey", jobids=["2", "3"])
    assert sorted(j["jobid"] for j in got) == ["2", "3"]


def test_selecting_more_named_job_ids_than_an_old_sqlite_binds(tmp_path):
    bound: list[int] = []

    class Counted:
        def __init__(self, db):
            self.db = db

        def execute(self, sql, values=()):
            bound.append(len(values))
            return self.db.execute(sql, values)

    named = [str(i) for i in range(1, 1201)]
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        _stored(db, *[_some(i, ended_at=1_000_000 + i * 60) for i in range(1, 1201)])
        got = store.select_jobs(Counted(db), "odyssey", jobids=named + named, lastn=1100)
    assert max(bound) <= 999, "a statement bound %d values" % max(bound)
    assert [j["jobid"] for j in got] == named[:99:-1], (
        "newest first, each job once, and capped as one statement caps them")


def test_a_running_job_is_never_selected_as_finished(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        _stored(db, _some(1, state="RUNNING"), _some(2, state="COMPLETED"))
        got = store.select_jobs(db, "odyssey")
    assert [j["jobid"] for j in got] == ["2"]


def test_the_selection_carries_every_column_the_table_prints(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        _stored(db, _some(1))
        got = store.select_jobs(db, "odyssey")[0]
    for column in ("jobid", "run_start", "user", "state", "nodes", "gpus_alloc",
                   "partition", "gpu_model", "elapsed_s", "started_at", "ended_at"):
        assert column in got, column


def test_filters_combine_rather_than_replace(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        _stored(db, _some(1, user="alice", partition="kempner"),
                _some(2, user="alice", partition="kempner_h100"),
                _some(3, user="bob", partition="kempner_h100"))
        got = store.select_jobs(db, "odyssey", user="alice", partition="kempner_h100")
    assert [j["jobid"] for j in got] == ["2"]


def _run(jobid_raw=41, run_start=993_600, ended_at=994_200, state="COMPLETED"):
    return store.Job(jobid_raw=jobid_raw, jobid=str(jobid_raw), run_start=run_start,
                     state=state, partition="kempner", user="alice", account="lab",
                     gpus_alloc=1, nodes=1, started_at=run_start, ended_at=ended_at,
                     elapsed_s=ended_at - run_start)


def test_two_runs_of_one_job_are_two_rows_not_one(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        for start, end, state in ((993_600, 993_660, "PREEMPTED"),
                                  (1_000_800, 1_001_400, "COMPLETED")):
            store.write_run(db, cluster="odyssey", step=60,
                            job=_run(run_start=start, ended_at=end, state=state))
        rows = db.execute("SELECT run_start, state FROM archived_jobs "
                          "WHERE jobid_raw = 41 ORDER BY run_start").fetchall()
    assert rows == [(993_600, "PREEMPTED"), (1_000_800, "COMPLETED")]


def test_each_run_keeps_its_own_figures(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        for start, value in ((993_600, 10.0), (1_000_800, 90.0)):
            store.write_run(
                db, cluster="odyssey", job=_run(run_start=start, ended_at=start + 60),
                step=60,
                cards=[store.Card(jobid_raw=41, run_start=start, uuid="GPU-a", node="n1",
                                  minor="0")],
                fragments=[store.Fragment(jobid_raw=41, run_start=start, level="gpu",
                                          unit="GPU-a", metric="smact",
                                          first_stamp=start, values=[value])],
                figures=[store.Figure("gpu", "n1/0", "smact", value)])
        got = db.execute("SELECT run_start, value, samples FROM job_metrics "
                         "ORDER BY run_start").fetchall()
    assert got == [(993_600, 10.0, 1), (1_000_800, 90.0, 1)]


def test_the_capacity_no_series_can_imply_is_stored(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        store.write_run(
            db, cluster="odyssey", job=_run(), step=60,
            nodes=[store.NodeAlloc(jobid_raw=41, run_start=993_600, node="n1",
                                   cpus=32, total_memory=256 * 1024 ** 3)])
        got = db.execute("SELECT node, cpus, total_memory FROM archived_nodes").fetchall()
    assert got == [("n1", 32, 256 * 1024 ** 3)]


def test_a_shard_is_named_for_the_month_it_holds():
    assert store.shard_name(1_787_443_200) == "series-2026-08.sqlite3"


def test_a_window_belongs_to_the_shard_of_its_start():
    import calendar
    end_of_month = calendar.timegm((2026, 8, 31, 23, 0, 0, 0, 0, 0))
    assert store.shard_name(end_of_month) == "series-2026-08.sqlite3"
    assert store.shard_name(end_of_month + 7200) == "series-2026-09.sqlite3"


def test_yearly_shards_are_available_for_a_smaller_site():
    assert store.shard_name(1_787_443_200, "year") == "series-2026.sqlite3"


def test_shards_are_listed_newest_first(tmp_path):
    for name in ("series-2026-06.sqlite3", "series-2026-08.sqlite3",
                 "series-2026-07.sqlite3"):
        (tmp_path / name).write_text("")
    (tmp_path / "notes.txt").write_text("")
    got = [shard.name for shard in store.shards_in(str(tmp_path))]
    assert got == ["series-2026-08.sqlite3", "series-2026-07.sqlite3",
                   "series-2026-06.sqlite3"]


def test_a_shard_knows_the_span_it_covers(tmp_path):
    (tmp_path / "series-2026-08.sqlite3").write_text("")
    shard = store.shards_in(str(tmp_path))[0]
    assert shard.began <= 1_787_443_200 < shard.ended
    assert shard.ended - shard.began == 31 * 86400


@pytest.mark.parametrize("stamp", year_spelled("2026-08-01T00:00:00Z"), ids=ascii)
def test_a_collection_time_in_digits_other_than_ascii_is_no_time(stamp):
    assert store._epoch(stamp) is None
    assert store._pass("failed", 100, None, None, "", "", stamp).until is None


@pytest.mark.parametrize("month", spelled("2026-08"), ids=ascii)
def test_a_shard_named_in_digits_other_than_ascii_is_no_shard(tmp_path, month):
    (tmp_path / ("series-%s.sqlite3" % month)).write_text("")
    assert store.shards_in(str(tmp_path)) == []


def test_a_directory_with_no_shards_is_empty_not_an_error(tmp_path):
    assert store.shards_in(str(tmp_path)) == []
    assert store.shards_in(str(tmp_path / "nope")) == []


def test_the_four_levels_scope_reports_are_all_writable(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        store.write_run(db, cluster="odyssey", job=_job(), step=60, figures=[
            store.Figure("job", "", "smact", 1.0),
            store.Figure("gpu", "n1/0", "smact", 2.0),
            store.Figure("node", "n1", "smact", 3.0),
            store.Figure("host", "n1", "cpu", 4.0)])
        got = {r[0]: r[1] for r in db.execute("select level, value from job_metrics")}
    assert got == {"job": 1.0, "gpu": 2.0, "node": 3.0, "host": 4.0}


def test_a_run_with_nothing_to_archive_is_counted_apart_from_one_that_failed(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        store.mark_window(db, cluster="odyssey", window_start=993_600,
                          window_seconds=7200, step=60, metrics=(), partitions=(),
                          status="complete", presence="bare",
                          counters={"runs_found": 20, "runs_stored": 3,
                                    "runs_empty": 17, "runs_failed": 0})
        row = db.execute("select runs_empty, runs_failed, status "
                         "from scrape_windows").fetchone()
    assert tuple(row) == (17, 0, "complete"), \
        "a window whose only shortfall is sample-less jobs is finished, not partial"


def test_an_in_memory_store_touches_no_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with closing(store.connect(":memory:")) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        assert db.execute("SELECT COUNT(*) FROM scrape_windows").fetchone()[0] == 0
    assert list(tmp_path.iterdir()) == [], "connect(':memory:') created a file"


def _part(path, jobid_raw=41, run_start=993_600, ended=1_001_400, metric="smact"):
    with closing(store.connect(str(path))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        store.write_run(
            db, cluster="odyssey", step=60,
            job=store.Job(jobid_raw=jobid_raw, run_start=run_start, jobid=str(jobid_raw),
                          state="COMPLETED", partition="kempner", user="alice",
                          account="lab", gpu_model="NVIDIA H200", gpus_alloc=1, nodes=1,
                          started_at=run_start, ended_at=ended, elapsed_s=ended - run_start),
            cards=[store.Card(jobid_raw, run_start, "GPU-%d" % jobid_raw, "n1")],
            nodes=[store.NodeAlloc(jobid_raw, run_start, "n1", 4, 512)],
            fragments=[store.Fragment(jobid_raw, run_start, "gpu",
                                      "GPU-%d" % jobid_raw, metric, run_start,
                                      [1.0, 2.0])],
            figures=[store.Figure("job", "", metric, 1.5)])
    return str(path)


def test_a_part_is_folded_into_the_shard_whole(tmp_path):
    part = _part(tmp_path / "01-2026-03-1.sqlite3")
    with closing(store.connect(str(tmp_path / "series-2026-03.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        store.merge_into(db, part)
        assert db.execute("SELECT COUNT(*) FROM archived_jobs").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM archived_gpus").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM archived_nodes").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM gpu_scrapes").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM job_metrics").fetchone()[0] == 1


def test_the_samples_survive_the_fold_byte_for_byte(tmp_path):
    part = _part(tmp_path / "01-2026-03-1.sqlite3")
    with closing(store.connect(part, read_only=True)) as src, src:
        before = src.execute("SELECT encoding, series FROM gpu_scrapes").fetchone()
    with closing(store.connect(str(tmp_path / "series-2026-03.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        store.merge_into(db, part)
        after = db.execute("SELECT encoding, series FROM gpu_scrapes").fetchone()
    assert after[0] == before[0] and bytes(after[1]) == bytes(before[1])


def test_folding_the_same_part_twice_adds_nothing(tmp_path):
    part = _part(tmp_path / "01-2026-03-1.sqlite3")
    with closing(store.connect(str(tmp_path / "series-2026-03.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        store.merge_into(db, part)
        store.merge_into(db, part)
        assert db.execute("SELECT COUNT(*) FROM gpu_scrapes").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM archived_jobs").fetchone()[0] == 1


def test_two_parts_of_one_month_combine(tmp_path):
    one = _part(tmp_path / "01-2026-03-1.sqlite3", jobid_raw=41)
    two = _part(tmp_path / "02-2026-03-2.sqlite3", jobid_raw=42)
    with closing(store.connect(str(tmp_path / "series-2026-03.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        store.merge_into(db, one)
        store.merge_into(db, two)
        assert db.execute("SELECT COUNT(*) FROM archived_jobs").fetchone()[0] == 2
        assert {r[0] for r in db.execute("SELECT jobid_raw FROM gpu_scrapes")} == {41, 42}


def _shard_with_a_stray_card(tmp_path, jobid_raw=41, run_start=993_600):
    db = store.connect(str(tmp_path / "series-2026-03.sqlite3"))
    store.pin_grid(db, 7200, 60, "odyssey")
    store.write_run(
        db, cluster="odyssey", step=60,
        job=store.Job(jobid_raw=jobid_raw, run_start=run_start, jobid=str(jobid_raw),
                      state="COMPLETED", partition="kempner", user="alice", account="lab",
                      gpu_model="NVIDIA H200", gpus_alloc=1, nodes=1, started_at=run_start,
                      ended_at=1_001_400, elapsed_s=1_001_400 - run_start),
        cards=[store.Card(jobid_raw, run_start, "GPU-OLD", "n0")],
        nodes=[store.NodeAlloc(jobid_raw, run_start, "n0", 4, 512)],
        fragments=[store.Fragment(jobid_raw, run_start, "gpu", "GPU-OLD", "smact",
                                  run_start, [90.0, 90.0])],
        figures=[store.Figure("gpu", "GPU-OLD", "smact", 90.0)])
    return db


def test_a_re_collected_run_replaces_the_cards_the_shard_held(tmp_path):
    part = _part(tmp_path / "01-2026-03-1.sqlite3")
    with closing(_shard_with_a_stray_card(tmp_path)) as db, db:
        store.merge_into(db, part)
        assert [r[0] for r in db.execute("SELECT uuid FROM archived_gpus")] == ["GPU-41"]
        assert [r[0] for r in db.execute("SELECT uuid FROM gpu_scrapes")] == ["GPU-41"]
        assert [r[0] for r in db.execute("SELECT node FROM archived_nodes")] == ["n1"]
        assert "GPU-OLD" not in {r[0] for r in db.execute("SELECT unit FROM job_metrics")}


def test_a_run_the_part_does_not_hold_is_left_alone(tmp_path):
    part = _part(tmp_path / "01-2026-03-1.sqlite3", jobid_raw=42)
    with closing(_shard_with_a_stray_card(tmp_path, jobid_raw=41)) as db, db:
        store.merge_into(db, part)
        assert {(r[0], r[1]) for r in db.execute("SELECT jobid_raw, uuid FROM archived_gpus")} \
            == {(41, "GPU-OLD"), (42, "GPU-42")}


def test_a_part_with_no_series_for_a_run_does_not_blank_the_shards(tmp_path):
    part = tmp_path / "01-2026-03-1.sqlite3"
    with closing(store.connect(str(part))) as src, src:
        store.pin_grid(src, 7200, 60, "odyssey")
        store.write_run(
            src, cluster="odyssey", step=60, series=False,
            job=store.Job(jobid_raw=41, run_start=993_600, jobid="41", state="COMPLETED",
                          partition="kempner", user="alice", account="lab",
                          gpu_model="NVIDIA H200", gpus_alloc=1, nodes=1,
                          started_at=993_600, ended_at=1_001_400, elapsed_s=7_800))
    with closing(_shard_with_a_stray_card(tmp_path)) as db, db:
        store.merge_into(db, str(part))
        assert [r[0] for r in db.execute("SELECT uuid FROM gpu_scrapes")] == ["GPU-OLD"]


def _snapshot(path):
    """Every row of every table a merge writes, to compare a shard before and after."""
    db = sqlite3.connect(str(path))
    try:
        return {table: sorted(db.execute("SELECT * FROM %s" % table).fetchall(), key=repr)
                for table in store._MERGE_TABLES}
    finally:
        db.close()


class _FailingAt:
    """A shard connection whose first write to `table` fails the way a full disk would."""

    def __init__(self, db, table):
        self.db, self.table = db, table

    def __enter__(self):
        self.db.__enter__()
        return self

    def __exit__(self, *exc):
        return self.db.__exit__(*exc)

    def execute(self, *args):
        return self.db.execute(*args)

    def executemany(self, statement, rows):
        if statement.startswith("INSERT INTO %s " % self.table):
            raise sqlite3.OperationalError("disk I/O error")
        return self.db.executemany(statement, rows)


@pytest.mark.parametrize("table", ["archived_gpus", "gpu_scrapes", "job_metrics"])
def test_a_merge_that_fails_part_way_leaves_the_shard_as_it_was(tmp_path, table):
    part = _part(tmp_path / "01-2026-03-1.sqlite3")
    shard = tmp_path / "series-2026-03.sqlite3"
    _shard_with_a_stray_card(tmp_path).close()
    before = _snapshot(shard)
    db = store.connect(str(shard))
    try:
        with pytest.raises(sqlite3.OperationalError):
            store.merge_into(_FailingAt(db, table), part)
    finally:
        db.close()
    assert _snapshot(shard) == before, "the run's markers or samples changed in a failed merge"


_KILLED_MID_FOLD = textwrap.dedent("""
    import os
    import sys

    from sgpu.scope import store


    class Dying:
        def __init__(self, db):
            self.db = db

        def __enter__(self):
            self.db.__enter__()
            return self

        def __exit__(self, *exc):
            return self.db.__exit__(*exc)

        def execute(self, *args):
            return self.db.execute(*args)

        def executemany(self, statement, rows):
            if statement.startswith("INSERT INTO gpu_scrapes "):
                os._exit(3)
            return self.db.executemany(statement, rows)


    store.merge_into(Dying(store.connect(sys.argv[1])), sys.argv[2])
""")


def test_a_merge_killed_part_way_leaves_the_shard_as_it_was(tmp_path):
    part = _part(tmp_path / "01-2026-03-1.sqlite3")
    shard = tmp_path / "series-2026-03.sqlite3"
    _shard_with_a_stray_card(tmp_path).close()
    before = _snapshot(shard)
    src = str(pathlib.Path(store.__file__).resolve().parents[2])
    env = child_env.environment(PYTHONPATH=os.pathsep.join(
        [src] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])))
    done = subprocess.run([sys.executable, "-c", _KILLED_MID_FOLD, str(shard), part],
                          capture_output=True, text=True, timeout=120, env=env)
    assert done.returncode == 3, done.stderr
    store.connect(str(shard)).close()
    assert _snapshot(shard) == before, "a merge killed after clearing a run's samples lost them"


EARLIER = "2026-03-01T00:00:00Z"


def _earlier(tmp_path):
    """The shard of _shard_with_a_stray_card, its run's series stored at EARLIER for smact."""
    db = _shard_with_a_stray_card(tmp_path)
    db.execute("UPDATE archived_jobs SET first_seen = ?, collected_at = ?, series_at = ?, "
               "metrics = 'gpu:smact'", (EARLIER,) * 3)
    db.commit()
    return db


def _run_rows(db):
    return {table: db.execute("SELECT COUNT(*) FROM %s" % table).fetchone()[0]
            for table in ("archived_gpus", "archived_nodes", "gpu_scrapes", "host_scrapes",
                          "job_metrics")}


def _markers(db):
    return tuple(db.execute("SELECT collected_at, series_at, metrics FROM archived_jobs")
                 .fetchone())


def test_an_empty_answer_while_prometheus_holds_the_run_deletes_its_stored_rows(tmp_path):
    with closing(_earlier(tmp_path)) as db, db:
        done = store.write_empty(db, cluster="odyssey", job=_job(),
                                 metrics=["gpu:smact", "gpu:tensor"], held=True)
        assert done == ("replaced", EARLIER)
        assert set(_run_rows(db).values()) == {0}, "the run kept samples it was answered without"
        _collected, series_at, metrics = _markers(db)
        expired_at = db.execute("SELECT expired_at FROM archived_jobs").fetchone()[0]
    assert series_at not in ("", EARLIER) and metrics == "gpu:smact,gpu:tensor"
    assert expired_at == ""


def test_an_empty_answer_past_retention_keeps_the_rows_and_the_markers_that_stored_them(tmp_path):
    with closing(_earlier(tmp_path)) as db, db:
        before = _run_rows(db)
        done = store.write_empty(db, cluster="odyssey", job=_job(state="FAILED"),
                                 metrics=["gpu:smact", "gpu:tensor"], held=False)
        assert done == ("kept", EARLIER)
        assert _run_rows(db) == before
        assert _markers(db) == (EARLIER, EARLIER, "gpu:smact"), (
            "the kept samples were credited to a collection that found none")
        first_seen, state, expired_at = db.execute(
            "SELECT first_seen, state, expired_at FROM archived_jobs").fetchone()
    assert first_seen == EARLIER and state == "FAILED"
    assert expired_at not in ("", EARLIER)


@pytest.mark.parametrize("held, outcome, expired", [(True, "empty", 0), (False, "expired", 1)])
def test_an_empty_answer_for_a_run_with_nothing_stored_says_whether_prometheus_held_it(
        tmp_path, held, outcome, expired):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        done = store.write_empty(db, cluster="odyssey", job=_job(), held=held)
        row = db.execute("SELECT series_at <> '', expired_at <> '' FROM archived_jobs").fetchone()
    assert done == (outcome, "") and tuple(row) == (1, expired)


def _empty_part(path, held):
    with closing(store.connect(str(path))) as src, src:
        store.pin_grid(src, 7200, 60, "odyssey")
        store.write_empty(src, cluster="odyssey", job=_job(),
                          metrics=["gpu:smact", "gpu:tensor"], held=held)
    return str(path)


def test_a_part_that_found_a_run_empty_while_prometheus_held_it_deletes_the_shards_rows(
        tmp_path):
    part = _empty_part(tmp_path / "01-2026-03-1.sqlite3", held=True)
    with closing(_earlier(tmp_path)) as db, db:
        moved = store.merge_into(db, part)
        assert set(_run_rows(db).values()) == {0}, "the shard kept samples the part replaced"
        series_at = _markers(db)[1]
    assert series_at not in ("", EARLIER)
    assert moved["runs_emptied"] == 1 and moved["runs_kept"] == 0


def test_a_part_that_found_a_run_past_retention_keeps_the_shards_rows_and_markers(tmp_path):
    part = _empty_part(tmp_path / "01-2026-03-1.sqlite3", held=False)
    with closing(_earlier(tmp_path)) as db, db:
        before = _run_rows(db)
        moved = store.merge_into(db, part)
        assert _run_rows(db) == before
        assert _markers(db) == (EARLIER, EARLIER, "gpu:smact")
        assert db.execute("SELECT expired_at FROM archived_jobs").fetchone()[0] != ""
    assert moved["runs_kept"] == 1 and moved["runs_emptied"] == 0


def test_a_part_too_old_to_say_whether_prometheus_held_an_empty_run_keeps_the_shards_rows(
        tmp_path):
    part = tmp_path / "01-2026-03-1.sqlite3"
    with closing(store.connect(str(part))) as src, src:
        store.pin_grid(src, 7200, 60, "odyssey")
        store.write_run(src, cluster="odyssey", step=60, job=_job())
        src.execute("ALTER TABLE archived_jobs DROP COLUMN expired_at")
    with closing(_earlier(tmp_path)) as db, db:
        before = _run_rows(db)
        moved = store.merge_into(db, str(part))
        assert _run_rows(db) == before
        assert _markers(db) == (EARLIER, EARLIER, "gpu:smact")
    assert moved["runs_kept"] == 1


def test_a_merge_that_fails_after_deleting_an_emptied_runs_rows_leaves_the_shard_as_it_was(
        tmp_path):
    part = _empty_part(tmp_path / "01-2026-03-1.sqlite3", held=True)
    shard = tmp_path / "series-2026-03.sqlite3"
    _earlier(tmp_path).close()
    before = _snapshot(shard)
    db = store.connect(str(shard))
    try:
        with pytest.raises(sqlite3.OperationalError):
            store.merge_into(_FailingAt(db, "archived_jobs"), part)
    finally:
        db.close()
    assert _snapshot(shard) == before, "a failed merge lost the rows of a run it was emptying"


def test_a_part_built_on_another_grid_is_refused(tmp_path):
    part = tmp_path / "01-2026-03-1.sqlite3"
    with closing(store.connect(str(part))) as db, db:
        store.pin_grid(db, 43200, 60, "odyssey")
    with closing(store.connect(str(tmp_path / "series-2026-03.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        with pytest.raises(store.StoreError) as caught:
            store.merge_into(db, str(part))
    assert "grid" in str(caught.value).lower()


def test_a_part_for_another_cluster_is_refused(tmp_path):
    part = tmp_path / "01-2026-03-1.sqlite3"
    with closing(store.connect(str(part))) as db, db:
        store.pin_grid(db, 7200, 60, "elsewhere")
    with closing(store.connect(str(tmp_path / "series-2026-03.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        with pytest.raises(store.StoreError):
            store.merge_into(db, str(part))


def test_an_unpinned_part_is_refused_rather_than_assumed(tmp_path):
    part = tmp_path / "01-2026-03-1.sqlite3"
    store.connect(str(part)).close()
    with closing(store.connect(str(tmp_path / "series-2026-03.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        with pytest.raises(store.StoreError):
            store.merge_into(db, str(part))


def test_the_fold_reports_what_it_moved(tmp_path):
    part = _part(tmp_path / "01-2026-03-1.sqlite3")
    with closing(store.connect(str(tmp_path / "series-2026-03.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        moved = store.merge_into(db, part)
    assert moved["archived_jobs"] == 1 and moved["gpu_scrapes"] == 1


def test_the_months_a_part_actually_holds_can_be_asked(tmp_path):
    part = _part(tmp_path / "01-2026-03-1.sqlite3", ended=1_001_400)
    assert store.months_in(part) == {"1970-01"}, "dates come from the data, not the name"


def test_an_end_the_platform_cannot_show_is_in_no_month(tmp_path):
    part = _part(tmp_path / "01-2026-03-1.sqlite3", ended=-1)
    assert store.months_in(part) == set()


def test_a_run_keeps_its_account_and_qos(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        store.write_run(db, cluster="odyssey", step=60, job=store.Job(
            jobid_raw=41, run_start=993_600, jobid="41", state="COMPLETED",
            partition="kempner_eng", user="alice", account="kempner_lab",
            qos="kemp_gpu64_id46", gpu_model="NVIDIA H200", gpus_alloc=1, nodes=1,
            started_at=993_600, ended_at=994_200, elapsed_s=600))
        row = db.execute("SELECT account, qos, partition FROM archived_jobs").fetchone()
    assert tuple(row) == ("kempner_lab", "kemp_gpu64_id46", "kempner_eng")


def test_a_selection_from_the_store_carries_the_qos(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        store.write_run(db, cluster="odyssey", step=60, job=store.Job(
            jobid_raw=41, run_start=993_600, jobid="41", state="COMPLETED",
            partition="kempner", user="alice", account="lab", qos="normal",
            gpu_model="H200", gpus_alloc=1, nodes=1, started_at=993_600,
            ended_at=994_200, elapsed_s=600))
        found = store.select_jobs(db, "odyssey")
    assert found and found[0]["qos"] == "normal"


def test_a_shard_written_before_qos_existed_gains_the_column(tmp_path):
    path = str(tmp_path / "old.sqlite3")
    with closing(store.connect(path)) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        _run_write(db)
        db.execute("ALTER TABLE archived_jobs DROP COLUMN qos")
        assert "qos" not in {r[1] for r in db.execute("PRAGMA table_info(archived_jobs)")}
        before = db.execute("SELECT COUNT(*) FROM archived_jobs").fetchone()[0]
    with closing(store.connect(path)) as db, db:
        assert "qos" in {r[1] for r in db.execute("PRAGMA table_info(archived_jobs)")}
        assert db.execute("SELECT COUNT(*) FROM archived_jobs").fetchone()[0] == before
        assert db.execute("SELECT qos FROM archived_jobs").fetchone()[0] == ""


def test_the_archive_still_holds_no_job_name(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        columns = {r[1] for r in db.execute("PRAGMA table_info(archived_jobs)")}
    assert "qos" in columns and "account" in columns
    assert "name" not in columns and "job_name" not in columns


def test_a_merge_does_not_blank_a_column_the_part_never_had(tmp_path):
    part = tmp_path / "01-2026-03-1.sqlite3"
    _part(part)
    with closing(store.connect(str(part))) as db, db:
        db.execute("ALTER TABLE archived_jobs DROP COLUMN qos")
        assert "qos" not in {r[1] for r in db.execute("PRAGMA table_info(archived_jobs)")}

    shard = tmp_path / "series-2026-03.sqlite3"
    with closing(store.connect(str(shard))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        _run_write(db, job=_job(jobid_raw=41))
        db.execute("UPDATE archived_jobs SET qos = 'kemp_gpu64_id46'")
        store.merge_into(db, str(part))
        kept = db.execute("SELECT qos FROM archived_jobs WHERE jobid_raw = 41").fetchone()[0]
    assert kept == "kemp_gpu64_id46", "the merge blanked a column the part did not carry"


def test_a_run_round_trips_both_ends_of_the_wait(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        store.write_run(db, cluster="odyssey", step=60, job=store.Job(
            jobid_raw=41, run_start=993_600, jobid="41", state="COMPLETED",
            partition="kempner", user="alice", account="lab", qos="normal",
            gpu_model="H200", gpus_alloc=1, nodes=1,
            submitted_at=990_000, eligible_at=991_800,
            started_at=993_600, ended_at=994_200, elapsed_s=600))
        row = db.execute(
            "SELECT submitted_at, eligible_at, started_at - eligible_at "
            "FROM archived_jobs").fetchone()
    assert tuple(row) == (990_000, 991_800, 1800)


def test_a_selection_from_the_store_carries_both_ends(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        store.write_run(db, cluster="odyssey", step=60, job=store.Job(
            jobid_raw=41, run_start=993_600, jobid="41", state="COMPLETED",
            partition="kempner", user="alice", account="lab",
            gpu_model="H200", gpus_alloc=1, nodes=1,
            submitted_at=990_000, eligible_at=991_800,
            started_at=993_600, ended_at=994_200, elapsed_s=600))
        found = store.select_jobs(db, "odyssey")
    assert found and found[0]["submitted_at"] == 990_000
    assert found[0]["eligible_at"] == 991_800


def test_an_unknown_eligible_time_stays_null_rather_than_becoming_zero(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        _run_write(db)
        row = db.execute(
            "SELECT submitted_at, eligible_at FROM archived_jobs").fetchone()
    assert tuple(row) == (None, None)


def test_a_shard_written_before_the_wait_columns_gains_them(tmp_path):
    path = str(tmp_path / "old.sqlite3")
    with closing(store.connect(path)) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        _run_write(db)
        for column in ("submitted_at", "eligible_at"):
            db.execute("ALTER TABLE archived_jobs DROP COLUMN %s" % column)
        before = db.execute("SELECT COUNT(*) FROM archived_jobs").fetchone()[0]
    with closing(store.connect(path)) as db, db:
        held = {r[1] for r in db.execute("PRAGMA table_info(archived_jobs)")}
        assert {"submitted_at", "eligible_at"} <= held
        assert db.execute("SELECT COUNT(*) FROM archived_jobs").fetchone()[0] == before
        assert db.execute(
            "SELECT eligible_at FROM archived_jobs").fetchone()[0] is None


def test_a_run_written_without_series_is_collected_but_not_serialised(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        _run_write(db, job=_job(jobid_raw=41), frags=[], series=False)
        row = db.execute(
            "SELECT collected_at <> '', series_at <> '' FROM archived_jobs").fetchone()
    assert tuple(row) == (1, 0)


def test_an_ordinary_write_sets_both(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        _run_write(db)
        row = db.execute(
            "SELECT collected_at <> '', series_at <> '' FROM archived_jobs").fetchone()
    assert tuple(row) == (1, 1)


def test_the_skip_list_answers_the_question_it_was_asked(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        _run_write(db, job=_job(jobid_raw=41), frags=[], series=False)
        runs = [(41, 993_600)]
        assert store.collected_runs(db, "odyssey", runs) == set(), (
            "a run with no series was reported as having them")
        assert store.collected_runs(db, "odyssey", runs, require_series=False) == {(41, 993_600)}


def test_a_failed_write_sets_neither_marker(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        _run_write(db, job=_job(jobid_raw=41), complete=False)
        row = db.execute(
            "SELECT collected_at <> '', series_at <> '' FROM archived_jobs").fetchone()
    assert tuple(row) == (0, 0)


def test_a_shard_written_before_the_two_new_columns_gains_them(tmp_path):
    path = str(tmp_path / "old.sqlite3")
    with closing(store.connect(path)) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        _run_write(db)
        db.execute("ALTER TABLE archived_jobs DROP COLUMN series_at")
        db.execute("ALTER TABLE scrape_windows DROP COLUMN runs_thin")
        before = db.execute("SELECT COUNT(*) FROM archived_jobs").fetchone()[0]
    with closing(store.connect(path)) as db, db:
        assert "series_at" in {r[1] for r in db.execute("PRAGMA table_info(archived_jobs)")}
        assert "runs_thin" in {r[1] for r in db.execute("PRAGMA table_info(scrape_windows)")}
        assert db.execute("SELECT COUNT(*) FROM archived_jobs").fetchone()[0] == before


def test_the_migration_credits_old_runs_with_the_series_they_already_have(tmp_path):
    path = str(tmp_path / "old.sqlite3")
    with closing(store.connect(path)) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        _run_write(db, job=_job(jobid_raw=41))
        _run_write(db, job=_job(jobid_raw=42), complete=False)
        db.execute("ALTER TABLE archived_jobs DROP COLUMN series_at")
    with closing(store.connect(path)) as db, db:
        got = dict(db.execute("SELECT jobid_raw, series_at <> '' FROM archived_jobs"))
    assert got[41] == 1, "a collected run was left owing series it already has"
    assert got[42] == 0, "an uncollected run was credited with series"


def test_the_skip_list_agrees_with_the_migration(tmp_path):
    path = str(tmp_path / "old.sqlite3")
    with closing(store.connect(path)) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        _run_write(db, job=_job(jobid_raw=41))
        db.execute("ALTER TABLE archived_jobs DROP COLUMN series_at")
    with closing(store.connect(path)) as db, db:
        assert store.collected_runs(db, "odyssey", [(41, 993_600)]) == {(41, 993_600)}


def test_runs_thin_is_a_counter_the_window_can_record(tmp_path):
    with closing(store.connect(str(tmp_path / "s.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        store.mark_window(db, cluster="odyssey", window_start=993_600, window_seconds=7200,
                          step=60, metrics=["smact"], partitions=["kempner"],
                          status="complete", counters={"runs_thin": 7}, presence="bare")
        assert db.execute(
            "SELECT runs_thin FROM scrape_windows").fetchone()[0] == 7


def test_a_merge_credits_series_a_part_is_too_old_to_have_marked(tmp_path):
    part = tmp_path / "01-2026-03-1.sqlite3"
    _part(part)
    with closing(store.connect(str(part))) as db, db:
        db.execute("ALTER TABLE archived_jobs DROP COLUMN series_at")
        assert "series_at" not in {r[1] for r in db.execute(
            "PRAGMA table_info(archived_jobs)")}

    shard = tmp_path / "series-2026-03.sqlite3"
    with closing(store.connect(str(shard))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        store.merge_into(db, str(part))
        got = db.execute(
            "SELECT collected_at <> '', series_at <> '' FROM archived_jobs "
            "WHERE jobid_raw = 41").fetchone()
    assert tuple(got) == (1, 1), "the merged run was left owing series it has"


def test_a_merge_does_not_credit_a_run_the_part_never_collected(tmp_path):
    part = tmp_path / "02-2026-03-2.sqlite3"
    with closing(store.connect(str(part))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        store.write_run(db, cluster="odyssey", step=60,
                        job=_job(jobid_raw=77), complete=False)
        db.execute("ALTER TABLE archived_jobs DROP COLUMN series_at")

    shard = tmp_path / "series-2026-03b.sqlite3"
    with closing(store.connect(str(shard))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        store.merge_into(db, str(part))
        got = db.execute(
            "SELECT collected_at <> '', series_at <> '' FROM archived_jobs "
            "WHERE jobid_raw = 77").fetchone()
    assert tuple(got) == (0, 0)


def test_a_merge_still_overwrites_what_the_part_does_carry(tmp_path):
    part = _part(tmp_path / "01-2026-03-1.sqlite3")
    shard = tmp_path / "series-2026-03.sqlite3"
    with closing(store.connect(str(shard))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        _run_write(db, job=_job(jobid_raw=41, state="RUNNING"))
        store.merge_into(db, part)
        state = db.execute("SELECT state FROM archived_jobs WHERE jobid_raw = 41").fetchone()[0]
    assert state == "COMPLETED", "the part's own value did not win"


def test_a_part_too_old_to_list_its_metrics_clears_the_list_of_the_runs_it_replaces(tmp_path):
    part = _part(tmp_path / "01-2026-03-1.sqlite3")
    with closing(store.connect(part)) as db, db:
        db.execute("ALTER TABLE archived_jobs DROP COLUMN metrics")
    shard = tmp_path / "series-2026-03.sqlite3"
    with closing(store.connect(str(shard))) as db, db:
        store.pin_grid(db, 7200, 60, "odyssey")
        store.write_run(db, cluster="odyssey", step=60, job=_job(jobid_raw=41),
                        cards=[store.Card(41, 993_600, "GPU-a", "n1")], fragments=[_frag()],
                        metrics=store.scoped_metrics(("smact", "tensor"), ()))
        store.merge_into(db, part)
        listed = db.execute("SELECT metrics FROM archived_jobs WHERE jobid_raw = 41").fetchone()
    assert listed[0] == "", "the shard kept claiming tensor for samples the part replaced"


def test_every_job_column_reads_back_the_value_it_was_given(tmp_path):
    """Guards _JOB_COLUMNS against drift from write_run's positional tuple.

    Values are distinct so a swap shows.
    """
    db = store.connect(str(tmp_path / "a.sqlite3"))
    job = store.Job(
        jobid_raw=4242, run_start=1_000_000, jobid="4242", state="TIMEOUT",
        partition="kempner_h100", user="carol", account="kempner_lab", qos="gpu_requeue",
        gpu_model="NVIDIA H100", gpus_alloc=3, nodes=2,
        submitted_at=999_000, eligible_at=999_500, started_at=1_000_000,
        ended_at=1_003_000, elapsed_s=3000,
        timelimit_s=86_400, timelimit="1-00:00:00",
        cpus_alloc=48, mem_alloc_bytes=549_755_813_888)
    store.write_run(db, cluster="odyssey", step=60, job=job)

    row = db.execute(
        "SELECT %s FROM archived_jobs" % ", ".join(store._JOB_FIELDS)).fetchone()
    got = dict(zip(store._JOB_FIELDS, row))
    for field in ("timelimit_s", "timelimit", "cpus_alloc", "mem_alloc_bytes",
                  "elapsed_s", "gpus_alloc", "nodes", "qos", "state"):
        assert got[field] == getattr(job, field), (
            "%s read back %r, was written %r" % (field, got[field], getattr(job, field)))
    db.close()


def test_an_archive_without_the_allocation_columns_gains_them_on_connect(tmp_path):
    import sqlite3
    dropped = {"timelimit_s", "timelimit", "cpus_alloc", "mem_alloc_bytes"}
    kept, seen = [], set()
    for line in store.schema_sql().splitlines():
        name_of = line.strip().split(" ")[0].strip(",")
        if name_of in dropped:
            seen.add(name_of)
            continue
        kept.append(line)
    assert seen == dropped, "store.sql no longer declares %s as this helper matches" % (
        dropped - seen)
    old = "\n".join(kept)
    path = str(tmp_path / "old.sqlite3")
    raw = sqlite3.connect(path)
    raw.executescript(old)
    raw.execute("INSERT INTO archived_jobs (cluster, jobid_raw, run_start, jobid, state,"
                " elapsed_s, first_seen, last_seen)"
                " VALUES ('odyssey', 7, 1000, '7', 'COMPLETED', 600, 'x', 'x')")
    raw.commit()
    raw.close()

    db = store.connect(path)
    present = {row[1] for row in db.execute("PRAGMA table_info(archived_jobs)")}
    assert {"timelimit_s", "timelimit", "cpus_alloc", "mem_alloc_bytes"} <= present
    assert db.execute("SELECT elapsed_s, timelimit_s, cpus_alloc FROM archived_jobs"
                      ).fetchone() == (600, None, 0), (
        "an existing row keeps its elapsed and takes the defaults for what was never fetched")
    db.close()


def test_the_environment_beats_a_configured_locking_choice(monkeypatch):
    monkeypatch.setenv(store.NOLOCK_ENV, "0")
    assert store.needs_nolock("/archive/x/series.sqlite3", True) is False
    monkeypatch.setenv(store.NOLOCK_ENV, "1")
    assert store.needs_nolock("/archive/x/series.sqlite3", False) is True
    monkeypatch.delenv(store.NOLOCK_ENV)
    assert store.needs_nolock("/archive/x/series.sqlite3", True) is True
