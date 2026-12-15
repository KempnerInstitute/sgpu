import json
import sqlite3
import warnings
from contextlib import closing

import pytest

from sgpu import _lockprobe
from sgpu.sweep import load_store as load
from sgpu.sweep import settings


def test_loading_a_file_closes_it_before_the_load_returns(tmp_path):
    path = tmp_path / "idle_gpu.jsonl"
    path.write_text("\n")
    with closing(sqlite3.connect(":memory:")) as db, warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always", ResourceWarning)
        assert load.load_file(db, str(path)) == (0, 0)
    assert [str(w.message) for w in seen if issubclass(w.category, ResourceWarning)] == []


def _record(run_id="R1", jobid="100", partition="gpu", qualified=True, verdict="wasteful",
            window="180m"):
    return {
        "run_id": run_id, "partition": partition, "jobid": jobid,
        "name": "train", "user": "alice", "account": "lab",
        "label": "wasteful", "verdict": verdict, "window": window, "withheld": "",
        "qualified": qualified, "summary": "idle", "observed_at": run_id,
        "sweep_metrics": {"GPU%": 0.0, "CPU%": 1.5},
        "verdict_metrics": [
            {"unit": "node01:0", "metric": "GPU%", "model": "H100", "n": 180,
             "expected": 180, "min": 0.0, "max": 0.0, "mean": 0.0, "swing": 0.0,
             "below_share": 1.0, "idlemax_s": 10800, "idle_s": 10800,
             "active_s": 0, "missing_s": 0, "shape": "flat-idle"},
        ],
    }


def _write(tmp_path, records, name="idle.jsonl"):
    path = tmp_path / name
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return str(path)


def test_a_stalled_probe_refuses_loading_before_creating_the_store(tmp_path, monkeypatch):
    path = _write(tmp_path, [_record()])
    store = tmp_path / "idle.sqlite3"
    monkeypatch.setattr(settings, "needs_nolock", lambda store: False)

    def stalled(home):
        raise _lockprobe.Stalled("x")

    monkeypatch.setattr(_lockprobe, "check", stalled)
    with pytest.raises(settings.ConfigError) as raised:
        load.run_from(load.LoadJobsArgs(files=(path,), db=str(store)))
    assert str(tmp_path) in str(raised.value)
    assert not store.exists()


def test_nolock_skips_the_probe_used_by_normal_loads(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(settings, "needs_nolock", lambda store: False)
    monkeypatch.setattr(_lockprobe, "check", lambda home: calls.append(home))
    store = str(tmp_path / "idle.sqlite3")
    path = _write(tmp_path, [_record()])
    assert load.run_from(load.LoadJobsArgs(files=(path,), db=store)) == 0
    assert calls == [str(tmp_path)]
    path = _write(tmp_path, [_record()], name="nolock.jsonl")
    assert load.run_from(load.LoadJobsArgs(files=(path,), db=store, nolock=True)) == 0
    assert calls == [str(tmp_path)]


@pytest.fixture
def db(tmp_path):
    handle = load.connect(str(tmp_path / "idle.sqlite3"))
    yield handle
    handle.close()


def _window(db, run_id="R1", partition="gpu"):
    return db.execute("SELECT verdict_window FROM sweep_runs WHERE run_id = ? "
                      "AND partition = ?", (run_id, partition)).fetchone()[0]


def test_the_window_the_run_was_judged_over_is_stored(db, tmp_path):
    load.load_file(db, _write(tmp_path, [_record(window="45m")]))
    assert _window(db) == "45m"


def test_a_store_written_before_the_column_existed_gains_it(tmp_path):
    path = str(tmp_path / "old.sqlite3")
    import sqlite3
    old = sqlite3.connect(path)
    old.execute("""CREATE TABLE sweep_runs (
        run_id TEXT NOT NULL, partition TEXT NOT NULL, source_file TEXT NOT NULL,
        loaded_at TEXT NOT NULL, jobs INTEGER NOT NULL, qualified INTEGER NOT NULL,
        PRIMARY KEY (run_id, partition))""")
    old.execute("INSERT INTO sweep_runs VALUES ('R0','gpu','f','L',1,1)")
    old.commit()
    old.close()

    db = load.connect(path)
    try:
        load.load_file(db, _write(tmp_path, [_record(window="45m")]))
        assert _window(db) == "45m"
        assert _window(db, run_id="R0") == ""
    finally:
        db.close()


def test_migrating_twice_is_harmless(tmp_path):
    path = str(tmp_path / "twice.sqlite3")
    for _ in range(3):
        db = load.connect(path)
        db.close()
    db = load.connect(path)
    try:
        load.load_file(db, _write(tmp_path, [_record()]))
        assert _window(db) == "180m"
    finally:
        db.close()


def test_an_artifact_without_a_window_still_loads(db, tmp_path):
    record = _record()
    del record["window"]
    load.load_file(db, _write(tmp_path, [record]))
    assert _window(db) == ""
    assert load.counts(db)["job_observations"] == 1


def test_a_file_loads(db, tmp_path):
    load.load_file(db, _write(tmp_path, [_record()]))
    assert load.counts(db) == {"sweep_runs": 1, "job_observations": 1,
                               "observation_sweep_metrics": 2,
                               "observation_metrics": 1}


def test_loading_the_same_file_again_duplicates_nothing(db, tmp_path):
    path = _write(tmp_path, [_record(jobid="100"), _record(jobid="101")])
    load.load_file(db, path)
    first = load.counts(db)
    for _ in range(3):
        load.load_file(db, path)
    assert load.counts(db) == first


def test_reloading_updates_a_changed_row_rather_than_adding_one(db, tmp_path):
    load.load_file(db, _write(tmp_path, [_record(qualified=True)]))
    load.load_file(db, _write(tmp_path, [_record(qualified=False, verdict="no-data")],
                              name="again.jsonl"))
    assert load.counts(db)["job_observations"] == 1
    row = db.execute("SELECT qualified, verdict FROM job_observations").fetchone()
    assert row == (0, "no-data")


def test_a_different_run_of_the_same_job_is_a_new_observation(db, tmp_path):
    load.load_file(db, _write(tmp_path, [_record(run_id="R1")]))
    load.load_file(db, _write(tmp_path, [_record(run_id="R2")], name="r2.jsonl"))
    assert load.counts(db)["job_observations"] == 2
    assert db.execute("SELECT strikes FROM repeat_offenders").fetchone()[0] == 2


def test_the_same_job_on_two_partitions_stays_apart(db, tmp_path):
    load.load_file(db, _write(tmp_path, [_record(partition="gpu")]))
    load.load_file(db, _write(tmp_path, [_record(partition="cpu")], name="b.jsonl"))
    assert load.counts(db)["job_observations"] == 2


def test_only_confirmed_observations_reach_the_repeat_offender_view():
    import sqlite3
    db = sqlite3.connect(":memory:")
    db.executescript(load.schema_sql())
    load._add_later_columns(db)
    for run in ("R1", "R2", "R3"):
        db.execute(
            "INSERT INTO job_observations (run_id, partition, jobid, label, verdict,"
            " qualified, observed_at) VALUES (?, 'gpu', '100', 'wasteful', 'no-data',"
            " 0, ?)", (run, run))
    db.commit()
    assert db.execute("SELECT COUNT(*) FROM repeat_offenders").fetchone()[0] == 0
    db.close()


def _keyed_by_jobid(path, legacy_column="", key="jobid, action"):
    """A store written before job_actions had its present key: PRIMARY KEY (key)."""
    import sqlite3
    sql = load.schema_sql()
    if "start_s" not in key:
        sql = sql.replace("    start_s    INTEGER NOT NULL DEFAULT 0,\n", legacy_column)
    sql = sql.replace("PRIMARY KEY (jobid, start_s, action, source)", "PRIMARY KEY (%s)" % key)
    db = sqlite3.connect(path)
    db.executescript(sql)
    load._add_later_columns(db)
    db.execute("INSERT INTO job_observations (run_id, partition, jobid, label, qualified,"
               " observed_at, start_s) VALUES ('R1', 'gpu', '100', 'wasteful', 1, 'R1',"
               " 1790000000)")
    for jobid, action, status, run in (("100", "kill", "done", "R1"),
                                       ("100", "email", "done", "R1"),
                                       ("200", "kill", "planned", "R9")):
        db.execute("INSERT INTO job_actions (jobid, action, status, decided_at, run_id,"
                   " partition, user, source) VALUES (?, ?, ?, '2026-08-13T00:00:00Z', ?,"
                   " 'gpu', 'alice', ?)",
                   (jobid, action, status, run, "killed" if action == "email" else ""))
    if "start_s" in key:
        db.execute("UPDATE job_actions SET start_s = 1790000000 WHERE jobid = '100'")
    db.commit()
    db.close()


def _layout(db):
    keyed = [row[1] for row in sorted(db.execute("PRAGMA table_info(job_actions)"),
                                      key=lambda row: row[5]) if row[5]]
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    indexes = {row[0] for row in db.execute(
        "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'job_actions'"
        " AND name NOT LIKE 'sqlite_%'")}
    return keyed, tables, indexes


@pytest.mark.parametrize("key", ["jobid, action", "jobid, start_s, action"])
def test_an_old_store_is_keyed_by_job_run_and_notice_with_starts_from_its_observations(
        tmp_path, key):
    path = str(tmp_path / "old.sqlite3")
    _keyed_by_jobid(path, key=key)
    for _ in range(2):
        db = load.connect(path)
        try:
            keyed, tables, indexes = _layout(db)
            rows = db.execute("SELECT jobid, start_s, action, source, status FROM job_actions"
                              " ORDER BY jobid, action").fetchall()
        finally:
            db.close()
        assert keyed == ["jobid", "start_s", "action", "source"]
        assert "job_actions_before" not in tables
        assert indexes == {"act_status", "act_user", "act_decided", "act_run", "act_jobid_raw"}
        assert rows == [("100", 1_790_000_000, "email", "killed", "done"),
                        ("100", 1_790_000_000, "kill", "", "done"),
                        ("200", 0, "kill", "", "planned")]


def test_a_rebuild_that_cannot_finish_leaves_the_old_store_as_it_was(tmp_path):
    import sqlite3
    path = str(tmp_path / "odd.sqlite3")
    _keyed_by_jobid(path, legacy_column="    legacy     TEXT NOT NULL DEFAULT '',\n")
    with pytest.raises(sqlite3.OperationalError):
        load.connect(path)
    db = sqlite3.connect(path)
    try:
        keyed, tables, indexes = _layout(db)
        count = db.execute("SELECT COUNT(*) FROM job_actions").fetchone()[0]
    finally:
        db.close()
    assert keyed == ["jobid", "action"] and "job_actions_before" not in tables
    assert indexes == {"act_status", "act_user", "act_decided", "act_run",
                       "act_jobid_raw"} and count == 3


def test_a_store_that_fails_while_it_is_set_up_is_closed(tmp_path, monkeypatch):
    opened = []

    def refuse(db):
        opened.append(db)
        raise sqlite3.OperationalError("no rebuild")

    monkeypatch.setattr(load, "_key_actions", refuse)
    with pytest.raises(sqlite3.OperationalError, match="no rebuild"):
        load.connect(str(tmp_path / "s.sqlite3"))
    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        opened[0].execute("SELECT 1")


@pytest.mark.parametrize("before", [False, True], ids=["new", "from-before-the-column"])
def test_a_store_opened_for_writing_indexes_the_raw_job_id_of_its_actions(tmp_path, before):
    import sqlite3
    path = str(tmp_path / "s.sqlite3")
    if before:
        raw = sqlite3.connect(path)
        raw.executescript(_schema_without(("jobid_raw",), "job_actions"))
        raw.commit()
        raw.close()
    db = load.connect(path)
    try:
        _, _, indexes = _layout(db)
        plan = db.execute("EXPLAIN QUERY PLAN SELECT jobid FROM job_actions"
                          " WHERE jobid_raw = ?", ("4242",)).fetchall()
    finally:
        db.close()
    assert "act_jobid_raw" in indexes
    assert any("act_jobid_raw" in str(step[-1]) for step in plan), plan


@pytest.mark.parametrize("before", [False, True], ids=["new", "from-before-the-column"])
def test_a_store_opened_for_writing_indexes_the_raw_job_id_of_its_observations(tmp_path,
                                                                               before):
    import sqlite3
    path = str(tmp_path / "s.sqlite3")
    if before:
        raw = sqlite3.connect(path)
        raw.executescript(_schema_without(("jobid_raw",), "job_observations"))
        raw.commit()
        raw.close()
    db = load.connect(path)
    try:
        plan = db.execute("EXPLAIN QUERY PLAN SELECT jobid FROM job_observations"
                          " WHERE jobid_raw = ?", ("4242",)).fetchall()
    finally:
        db.close()
    assert any("obs_jobid_raw" in str(step[-1]) for step in plan), plan


def test_a_loaded_file_is_renamed_so_ls_shows_what_reached_the_database(tmp_path):
    path = tmp_path / "idle_gpu.jsonl"
    path.write_text(json.dumps(_record()) + "\n")
    assert load.main([str(path), "--db", str(tmp_path / "w.sqlite3")]) == 0
    assert not path.exists()
    assert (tmp_path / ("idle_gpu.jsonl" + load.LOADED_SUFFIX)).exists()


def test_a_file_that_failed_to_load_keeps_its_name(tmp_path):
    path = tmp_path / "idle_gpu.jsonl"
    path.write_text("not json\n")
    assert load.main([str(path), "--db", str(tmp_path / "w.sqlite3")]) == 1
    assert path.exists()
    assert not (tmp_path / ("idle_gpu.jsonl" + load.LOADED_SUFFIX)).exists()


def test_a_failed_file_makes_the_run_exit_non_zero(tmp_path, capsys):
    bad = tmp_path / "malformed.jsonl"
    bad.write_text("this is not json\n")
    code = load.main([str(bad), "--db", str(tmp_path / "w.sqlite3")])
    assert code == 1
    err = capsys.readouterr().err
    assert "failed" in err and "not stored" in err


def test_the_good_files_in_a_mixed_batch_still_load(tmp_path, capsys):
    good = tmp_path / "good.jsonl"
    good.write_text(json.dumps(_record()) + "\n")
    bad = tmp_path / "bad.jsonl"
    bad.write_text("nonsense\n")
    store = str(tmp_path / "w.sqlite3")
    assert load.main([str(good), str(bad), "--db", store]) == 1
    db = load.connect(store)
    assert load.counts(db)["job_observations"] == 1
    db.close()


def test_a_bad_record_is_reported_not_raised(tmp_path, capsys):
    path = tmp_path / "incomplete.jsonl"
    path.write_text(json.dumps({"run_id": "R1"}) + "\n")
    assert load.main([str(path), "--db", str(tmp_path / "w.sqlite3")]) == 1
    assert "KeyError" in capsys.readouterr().err


def test_a_store_mode_that_is_not_a_permission_mode_creates_no_store(tmp_path, monkeypatch,
                                                                     capsys):
    config = tmp_path / "sweep.toml"
    config.write_text('[store]\nmode = "0880"\n')
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(config))
    settings._CONFIG_CACHE.clear()
    store = tmp_path / "w.sqlite3"
    assert load.main([_write(tmp_path, [_record()]), "--db", str(store)]) == 2
    assert ('[store] mode must be an octal file mode from "0000" to "0777", such as "0640", '
            "not '0880'") in capsys.readouterr().err
    assert not store.exists()


def test_a_clean_batch_exits_zero(tmp_path):
    path = tmp_path / "good.jsonl"
    path.write_text(json.dumps(_record()) + "\n")
    assert load.main([str(path), "--db", str(tmp_path / "w.sqlite3")]) == 0


def test_a_partial_file_leaves_no_half_loaded_run(db, tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(_record()) + "\n" + json.dumps({"run_id": "R1"}) + "\n")
    with pytest.raises(KeyError):
        load.load_file(db, str(path))
    assert load.counts(db)["job_observations"] == 0
    assert load.counts(db)["sweep_runs"] == 0


def test_a_record_written_before_the_gpu_pass_loads_and_reads_false(tmp_path):
    db = load.connect(str(tmp_path / "s.sqlite3"))
    load.load_file(db, _write(tmp_path, [_record()]))
    row = db.execute("SELECT gpu_label, gpu_verdict, gpu_qualified"
                     " FROM job_observations").fetchone()
    assert row == ("", "", 0), "absent is empty and 0, never the string ''  in an INTEGER"
    assert db.execute("SELECT typeof(gpu_qualified) FROM job_observations"
                      ).fetchone()[0] == "integer"
    db.close()


def test_the_gpu_flag_round_trips_when_the_sweep_recorded_one(tmp_path):
    record = _record()
    record.update(gpu_label="wasteful", gpu_verdict="wasteful", gpu_qualified=True)
    db = load.connect(str(tmp_path / "s.sqlite3"))
    load.load_file(db, _write(tmp_path, [record]))
    assert db.execute("SELECT gpu_qualified FROM job_observations").fetchone()[0] == 1
    db.close()


def test_a_store_written_before_the_gpu_columns_gains_them_on_connect(tmp_path):
    import sqlite3

    path = str(tmp_path / "old.sqlite3")
    old = _schema_without(("gpu_label", "gpu_verdict", "gpu_qualified"),
                          "job_observations")
    raw = sqlite3.connect(path)
    raw.executescript(old)
    raw.execute("INSERT INTO job_observations"
                " (run_id, partition, jobid, label, qualified, observed_at)"
                " VALUES ('R1','gpu','100','wasteful',1,'R1')")
    raw.commit()
    raw.close()

    db = load.connect(path)
    present = {row[1] for row in db.execute("PRAGMA table_info(job_observations)")}
    assert {"gpu_label", "gpu_verdict", "gpu_qualified"} <= present
    assert db.execute("SELECT qualified, gpu_qualified FROM job_observations"
                      ).fetchone() == (1, 0), "the existing row keeps its own verdict"
    indexes = {row[0] for row in db.execute(
        "SELECT name FROM sqlite_master WHERE type='index'")}
    assert "obs_gpu_qualified" in indexes, (
        "the index has to arrive after the ALTER, not from schema.sql, or opening an "
        "old store aborts on a column that is not there yet")
    db.close()


def test_the_allocation_is_stored_as_integers_not_as_empty_strings(tmp_path):
    record = _record()
    record.update(timelimit_s=86400, timelimit="1-00:00:00", cpus_alloc=32,
                  mem_alloc_bytes=256 * 1024 ** 3, gpus_alloc=2, nodes=1)
    db = load.connect(str(tmp_path / "s.sqlite3"))
    load.load_file(db, _write(tmp_path, [record]))
    row = db.execute("SELECT timelimit_s, timelimit, cpus_alloc, mem_alloc_bytes,"
                     " gpus_alloc, nodes FROM job_observations").fetchone()
    assert row == (86400, "1-00:00:00", 32, 256 * 1024 ** 3, 2, 1)
    for column in ("cpus_alloc", "mem_alloc_bytes", "gpus_alloc", "nodes"):
        assert db.execute("SELECT typeof(%s) FROM job_observations" % column
                          ).fetchone()[0] == "integer", column
    db.close()


def test_an_artifact_written_before_the_allocation_existed_loads_as_zero_and_null(tmp_path):
    db = load.connect(str(tmp_path / "s.sqlite3"))
    load.load_file(db, _write(tmp_path, [_record()]))
    row = db.execute("SELECT timelimit_s, timelimit, cpus_alloc, mem_alloc_bytes,"
                     " gpus_alloc, nodes FROM job_observations").fetchone()
    assert row == (None, "", 0, 0, 0, 0), (
        "absent is NULL for the limit and 0 for the counts -- never '', which SQLite would "
        "store in an INTEGER column and every later SUM would read wrongly")
    assert db.execute("SELECT typeof(cpus_alloc) FROM job_observations"
                      ).fetchone()[0] == "integer"
    db.close()


_MALFORMED = (
    ("start_s", 1_790_000_000.5),
    ("timelimit_s", 86_400.25),
    ("idle_now_s", float("inf")),
    ("min_idle_s", float("nan")),
    ("gpus_alloc", 1.9),
    ("cpus_alloc", True),
    ("mem_alloc_bytes", float("-inf")),
    ("nodes", "2"),
    ("start_s", False),
    ("start_s", "1790000000"),
    ("start_s", ""),
    ("gpus_alloc", 2 ** 63),
    ("start_s", -1),
    ("gpus_alloc", -1),
    ("nodes", -2),
    ("idle_now_s", -60),
    ("timelimit_s", -3600.0),
    ("qualified", "true"),
    ("qualified", 1),
    ("qualified", None),
    ("gpu_qualified", "false"),
    ("gpu_qualified", 0),
    ("gpu_qualified", None),
)


@pytest.mark.parametrize("column, value", _MALFORMED)
def test_a_malformed_number_or_flag_fails_its_whole_file(db, tmp_path, column, value):
    bad = _record(jobid="101")
    bad[column] = value
    with pytest.raises(ValueError, match="job 101: %s is" % column):
        load.load_file(db, _write(tmp_path, [_record(jobid="100"), bad]))
    assert set(load.counts(db).values()) == {0}


def test_a_malformed_record_is_reported_and_its_file_kept_to_load_again(tmp_path, capsys):
    record = _record()
    record["gpu_qualified"] = "false"
    path = tmp_path / "idle_gpu.jsonl"
    path.write_text(json.dumps(record) + "\n")
    store = str(tmp_path / "w.sqlite3")
    assert load.main([str(path), "--db", store]) == 1
    assert path.exists()
    assert "ValueError: job 100: gpu_qualified is 'false'" in capsys.readouterr().err
    db = load.connect(store)
    try:
        assert set(load.counts(db).values()) == {0}
    finally:
        db.close()


def test_whole_numbers_and_flags_read_back_as_the_sweep_wrote_them(db, tmp_path):
    record = _record(qualified=False)
    record.update(start_s=1_790_000_000, timelimit_s=None, idle_now_s=7200.0, min_idle_s=3600,
                  cpus_alloc=32, mem_alloc_bytes=256 * 1024 ** 3, gpus_alloc=2, nodes=None,
                  gpu_qualified=True)
    load.load_file(db, _write(tmp_path, [record]))
    columns = ("start_s", "timelimit_s", "idle_now_s", "min_idle_s", "cpus_alloc",
               "mem_alloc_bytes", "gpus_alloc", "nodes", "qualified", "gpu_qualified")
    row = db.execute("SELECT %s FROM job_observations" % ", ".join(columns)).fetchone()
    assert row == (1_790_000_000, None, 7200, 3600, 32, 256 * 1024 ** 3, 2, 0, 0, 1)
    kinds = db.execute("SELECT %s FROM job_observations"
                       % ", ".join("typeof(%s)" % c for c in columns)).fetchone()
    assert kinds == ("integer", "null") + ("integer",) * 8
    assert db.execute("SELECT jobs, qualified FROM sweep_runs").fetchone() == (1, 0)


def test_zero_is_a_count_and_a_time_not_a_malformed_value(db, tmp_path):
    record = _record()
    record.update(start_s=0, idle_now_s=0, min_idle_s=0, cpus_alloc=0, gpus_alloc=0, nodes=0)
    load.load_file(db, _write(tmp_path, [record]))
    assert db.execute("SELECT start_s, idle_now_s, min_idle_s, cpus_alloc, gpus_alloc, nodes"
                      " FROM job_observations").fetchone() == (0, 0, 0, 0, 0, 0)


def _schema_without(columns, table):
    """Built from the current schema; a git ref would drift and stop testing the migration."""
    kept, dropped = [], set()
    for line in load.schema_sql().splitlines():
        name = line.strip().split(" ")[0].strip(",")
        if name in columns:
            dropped.add(name)
            continue
        kept.append(line)
    assert dropped == set(columns), (
        "schema.sql no longer declares %s the way this helper matches"
        % (set(columns) - dropped))
    return "\n".join(kept)


_IDLE = "SELECT idle_rule, gpus_idle, idle_units FROM job_observations ORDER BY jobid"


def test_the_idle_rule_and_idle_gpus_of_a_record_are_stored(db, tmp_path):
    record = _record()
    record.update(idle_rule="any", gpus_idle=1, idle_units=["node02:1", "node01:0"])
    path = _write(tmp_path, [record, _record(jobid="200")])
    load.load_file(db, path)
    first = db.execute(_IDLE).fetchall()
    assert first == [("any", 1, json.dumps(["node01:0", "node02:1"], sort_keys=True)),
                     ("", None, "")]
    load.load_file(db, path)
    assert db.execute(_IDLE).fetchall() == first


def test_a_store_made_before_the_idle_columns_gains_them(tmp_path):
    path = str(tmp_path / "old.sqlite3")
    raw = sqlite3.connect(path)
    raw.executescript(_schema_without(("idle_rule",), "sweep_health"))
    raw.execute("INSERT INTO job_observations (run_id, partition, jobid, label, qualified,"
                " observed_at) VALUES ('R0', 'gpu', '1', 'ok', 0, 'R0')")
    raw.commit()
    raw.close()
    db = load.connect(path)
    try:
        assert db.execute(_IDLE).fetchall() == [("", None, "")]
        assert db.execute("SELECT idle_rule FROM sweep_health").fetchall() == []
    finally:
        db.close()


@pytest.mark.parametrize("rule", ["any", None])
def test_a_snapshot_with_or_without_its_idle_rule_loads(db, tmp_path, rule):
    from sgpu.sweep import load_actions
    snapshot = {"run_id": "R1", "partition": "gpu", "swept_at": "2026-11-11T12:00:00Z",
                "healthy": True, "identity_ok": True}
    if rule:
        snapshot["idle_rule"] = rule
    path = tmp_path / "R1.health.json"
    path.write_text(json.dumps(snapshot))
    assert load_actions.load_health(db, str(path)) == 1
    assert db.execute("SELECT idle_rule FROM sweep_health").fetchone() == (rule or "",)


_CPU_COLUMNS = ("job_kind", "cpu_label", "cpu_verdict", "cpu_qualified",
                "cpu_busy_cores", "cpus_idle", "cpu_idle_count", "cpu_idle_s")
_CPU_DEFAULTS = ("", "", "", 0, None, None, None, None)
_KIND_COUNTERS = ("cpu_good_jobs", "cpu_bad_jobs", "cpu_small_jobs", "cpu_candidates",
                  "cpu_qualified_jobs", "gpu_good_jobs", "gpu_bad_jobs", "good_jobs",
                  "bad_jobs", "kind_refused_jobs")


def test_a_new_store_has_each_cpu_observation_column(db):
    columns = {row[1]: row[2:5] for row in db.execute("PRAGMA table_info(job_observations)")}
    assert {name: columns[name] for name in _CPU_COLUMNS} == {
        "job_kind": ("TEXT", 1, "''"),
        "cpu_label": ("TEXT", 1, "''"),
        "cpu_verdict": ("TEXT", 1, "''"),
        "cpu_qualified": ("INTEGER", 1, "0"),
        "cpu_busy_cores": ("REAL", 0, None),
        "cpus_idle": ("INTEGER", 0, None),
        "cpu_idle_count": ("INTEGER", 0, None),
        "cpu_idle_s": ("INTEGER", 0, None),
    }


def test_a_new_store_has_each_kind_health_counter(db):
    columns = {row[1]: row[2:5] for row in db.execute("PRAGMA table_info(sweep_health)")}
    assert {name: columns[name] for name in _KIND_COUNTERS} == {
        name: ("INTEGER", 1, "0") for name in _KIND_COUNTERS
    }
    assert columns["cpu_idle_count"] == ("INTEGER", 0, None)


def test_a_new_store_indexes_cpu_qualification(db):
    indexes = {row[1] for row in db.execute("PRAGMA index_list(job_observations)")}
    assert "obs_cpu_qualified" in indexes
    assert [row[2] for row in db.execute("PRAGMA index_info(obs_cpu_qualified)")] == [
        "cpu_qualified", "observed_at",
    ]


def test_a_store_made_before_the_cpu_columns_gains_them_on_each_open(tmp_path):
    path = str(tmp_path / "old.sqlite3")
    with closing(sqlite3.connect(path)) as raw:
        raw.executescript(load.schema_sql())
        raw.execute("INSERT INTO job_observations (run_id, partition, jobid, label, qualified,"
                    " observed_at) VALUES ('R0', 'gpu', '1', 'ok', 0, 'R0')")
        raw.execute("INSERT INTO sweep_health (run_id, partition, swept_at, classified_jobs)"
                    " VALUES ('R0', 'gpu', 'R0', 7)")
        raw.commit()
    for _ in range(2):
        with closing(load.connect(path)) as db:
            assert db.execute("SELECT %s FROM job_observations"
                              % ", ".join(_CPU_COLUMNS)).fetchall() == [_CPU_DEFAULTS]
            assert db.execute("SELECT %s, cpu_idle_count FROM sweep_health"
                              % ", ".join(_KIND_COUNTERS)).fetchall() == [(0,) * 10 + (None,)]
            assert db.execute("SELECT label, qualified FROM job_observations").fetchall() == [("ok", 0)]
            assert db.execute("SELECT classified_jobs FROM sweep_health").fetchall() == [(7,)]
            assert [row[2] for row in db.execute("PRAGMA index_info(obs_cpu_qualified)")] == [
                "cpu_qualified", "observed_at",
            ]


def test_a_record_without_cpu_keys_loads_with_the_column_defaults(db, tmp_path):
    assert load.load_file(db, _write(tmp_path, [_record()])) == (1, 1)
    assert db.execute("SELECT %s FROM job_observations"
                      % ", ".join(_CPU_COLUMNS)).fetchone() == _CPU_DEFAULTS


@pytest.mark.parametrize("kind", ["cpu", "gpu"])
def test_each_cpu_record_value_round_trips(db, tmp_path, kind):
    record = _record()
    record.update(job_kind=kind, cpu_label="wasteful", cpu_verdict="no-data", cpu_qualified=True,
                  cpu_busy_cores=1.25, cpus_idle=6, cpu_idle_count=3, cpu_idle_s=7200)
    assert load.load_file(db, _write(tmp_path, [record])) == (1, 1)
    assert db.execute("SELECT %s FROM job_observations" % ", ".join(_CPU_COLUMNS)).fetchone() == (
        kind, "wasteful", "no-data", 1, 1.25, 6, 3, 7200,
    )
    assert db.execute("SELECT typeof(cpu_qualified), typeof(cpu_busy_cores), typeof(cpus_idle),"
                      " typeof(cpu_idle_count), typeof(cpu_idle_s) FROM job_observations").fetchone() == (
        "integer", "real", "integer", "integer", "integer",
    )


@pytest.mark.parametrize("value", [None, 0, 0.5, 2])
def test_nullable_cpu_busy_cores_round_trips(db, tmp_path, value):
    record = _record()
    record["cpu_busy_cores"] = value
    load.load_file(db, _write(tmp_path, [record]))
    assert db.execute("SELECT cpu_busy_cores FROM job_observations").fetchone() == (value,)


@pytest.mark.parametrize("value", [None, 0, 2.0])
def test_nullable_cpu_whole_numbers_round_trip(db, tmp_path, value):
    record = _record()
    record.update(cpus_idle=value, cpu_idle_count=value, cpu_idle_s=value, cpu_qualified=False)
    load.load_file(db, _write(tmp_path, [record]))
    expected = None if value is None else int(value)
    assert db.execute("SELECT cpus_idle, cpu_idle_count, cpu_idle_s, cpu_qualified"
                      " FROM job_observations").fetchone() == (expected, expected, expected, 0)


def test_each_kind_health_counter_round_trips(db, tmp_path):
    from sgpu.sweep import load_actions
    snapshot = {"run_id": "R1", "partition": "cpu", "swept_at": "2026-11-11T12:00:00Z",
                "healthy": True, "identity_ok": True, "slurm_jobs": 20,
                "classified_jobs": 20, "measured_jobs": 20, "cpu_idle_count": 3}
    values = (2, 4, 1, 3, 2, 5, 6, 7, 10, 2)
    snapshot.update(zip(_KIND_COUNTERS, values))
    path = tmp_path / "R1.health.json"
    path.write_text(json.dumps(snapshot))
    assert load_actions.load_health(db, str(path)) == 1
    assert db.execute("SELECT %s, cpu_idle_count FROM sweep_health"
                      % ", ".join(_KIND_COUNTERS)).fetchone() == values + (3,)


def test_a_snapshot_without_kind_counters_loads_with_zero_and_null(db, tmp_path):
    from sgpu.sweep import load_actions
    snapshot = {"run_id": "R1", "partition": "gpu", "swept_at": "2026-11-11T12:00:00Z",
                "healthy": True, "identity_ok": True}
    path = tmp_path / "R1.health.json"
    path.write_text(json.dumps(snapshot))
    assert load_actions.load_health(db, str(path)) == 1
    assert db.execute("SELECT %s, cpu_idle_count FROM sweep_health"
                      % ", ".join(_KIND_COUNTERS)).fetchone() == (0,) * 10 + (None,)


def test_loading_a_cpu_record_twice_changes_no_observation_or_metric(db, tmp_path):
    record = _record()
    record.update(job_kind="cpu", cpu_label="wasteful", cpu_verdict="wasteful", cpu_qualified=True,
                  cpu_busy_cores=0.25, cpus_idle=7, cpu_idle_count=2, cpu_idle_s=3600)
    path = _write(tmp_path, [record])
    assert load.load_file(db, path) == (1, 1)
    tables = ("job_observations", "observation_sweep_metrics", "observation_metrics")
    before = {table: db.execute("SELECT * FROM %s" % table).fetchall() for table in tables}
    assert load.load_file(db, path) == (1, 1)
    assert {table: db.execute("SELECT * FROM %s" % table).fetchall() for table in tables} == before
    assert db.execute("SELECT COUNT(*), jobs, qualified FROM sweep_runs").fetchone() == (1, 1, 1)


@pytest.mark.parametrize("value", ["false", 0, 1, None])
def test_a_cpu_qualified_value_of_the_wrong_type_refuses_the_whole_file(db, tmp_path, value):
    record = _record(jobid="101")
    record["cpu_qualified"] = value
    with pytest.raises(ValueError) as error:
        load.load_file(db, _write(tmp_path, [_record(), record]))
    assert str(error.value) == "job 101: cpu_qualified is %r, not true or false" % value
    assert set(load.counts(db).values()) == {0}


@pytest.mark.parametrize("column", ["cpus_idle", "cpu_idle_count", "cpu_idle_s"])
@pytest.mark.parametrize("value", ["2", True, -1, 1.5, float("inf"), float("nan"), 2 ** 63])
def test_a_bad_cpu_whole_number_refuses_the_whole_file(db, tmp_path, column, value):
    record = _record(jobid="101")
    record[column] = value
    with pytest.raises(ValueError) as error:
        load.load_file(db, _write(tmp_path, [_record(), record]))
    assert str(error.value) == "job 101: %s is %r, not a whole number of 0 or more" % (column, value)
    assert set(load.counts(db).values()) == {0}


@pytest.mark.parametrize("value", ["1.5", True, -0.5, float("inf"), float("-inf"), float("nan"), [], {}])
def test_a_bad_cpu_busy_cores_value_refuses_the_whole_file(db, tmp_path, value):
    record = _record(jobid="101")
    record["cpu_busy_cores"] = value
    with pytest.raises(ValueError) as error:
        load.load_file(db, _write(tmp_path, [_record(), record]))
    assert str(error.value) == "job 101: cpu_busy_cores is %r, not a finite number of 0 or more" % value
    assert set(load.counts(db).values()) == {0}


def test_cpu_busy_cores_too_large_for_a_float_refuses_the_whole_file(db, tmp_path):
    value = 10 ** 309
    record = _record(jobid="101")
    record["cpu_busy_cores"] = value
    with pytest.raises(ValueError) as error:
        load.load_file(db, _write(tmp_path, [_record(), record]))
    assert not isinstance(error.value, OverflowError)
    assert str(error.value) == "job 101: cpu_busy_cores is %r, not a finite number of 0 or more" % value
    assert set(load.counts(db).values()) == {0}


@pytest.mark.parametrize("column", ["job_kind", "cpu_label", "cpu_verdict"])
@pytest.mark.parametrize("value", [None, True, 1, [], {}])
def test_a_cpu_text_value_of_the_wrong_type_refuses_the_whole_file(db, tmp_path, column, value):
    record = _record(jobid="101")
    record[column] = value
    with pytest.raises(ValueError) as error:
        load.load_file(db, _write(tmp_path, [_record(), record]))
    assert str(error.value) == "job 101: %s is %r, not text" % (column, value)
    assert set(load.counts(db).values()) == {0}


def test_cpu_qualification_has_a_database_check(db, tmp_path):
    load.load_file(db, _write(tmp_path, [_record()]))
    with pytest.raises(sqlite3.IntegrityError, match="CHECK constraint failed"):
        db.execute("UPDATE job_observations SET cpu_qualified = 2")
    assert db.execute("SELECT cpu_qualified FROM job_observations").fetchone() == (0,)


def test_loading_a_kind_health_snapshot_twice_changes_nothing(db, tmp_path):
    from sgpu.sweep import load_actions
    snapshot = {"run_id": "R1", "partition": "cpu", "swept_at": "2026-11-11T12:00:00Z",
                "healthy": True, "identity_ok": True, "slurm_jobs": 20,
                "classified_jobs": 20, "measured_jobs": 20, "cpu_idle_count": 0}
    values = (2, 4, 1, 3, 2, 5, 6, 7, 10, 2)
    snapshot.update(zip(_KIND_COUNTERS, values))
    path = tmp_path / "R1.health.json"
    path.write_text(json.dumps(snapshot))
    assert load_actions.load_health(db, str(path)) == 1
    before = db.execute("SELECT * FROM sweep_health").fetchall()
    assert load_actions.load_health(db, str(path)) == 1
    assert db.execute("SELECT * FROM sweep_health").fetchall() == before
    assert db.execute("SELECT %s, cpu_idle_count FROM sweep_health"
                      % ", ".join(_KIND_COUNTERS)).fetchall() == [values + (0,)]


@pytest.mark.parametrize("with_counters", [True, False])
def test_reloading_health_replaces_kind_counters_only_in_its_partition(db, tmp_path, with_counters):
    from sgpu.sweep import load_actions
    snapshot = {"run_id": "R1", "partition": "cpu", "swept_at": "2026-11-11T12:00:00Z",
                "healthy": True, "identity_ok": True, "slurm_jobs": 20,
                "classified_jobs": 20, "measured_jobs": 20, "cpu_idle_count": 3}
    values = (2, 4, 1, 3, 2, 5, 6, 7, 10, 2)
    snapshot.update(zip(_KIND_COUNTERS, values))
    path = tmp_path / "R1.health.json"
    for partition in ("cpu", "gpu"):
        snapshot["partition"] = partition
        path.write_text(json.dumps(snapshot))
        assert load_actions.load_health(db, str(path)) == 1
    snapshot["partition"] = "cpu"
    for column in (*_KIND_COUNTERS, "cpu_idle_count"):
        if with_counters:
            snapshot[column] = 0
        else:
            del snapshot[column]
    path.write_text(json.dumps(snapshot))
    assert load_actions.load_health(db, str(path)) == 1
    assert db.execute("SELECT partition, %s, cpu_idle_count FROM sweep_health ORDER BY partition"
                      % ", ".join(_KIND_COUNTERS)).fetchall() == [
        ("cpu",) + (0,) * 10 + (0 if with_counters else None,),
        ("gpu",) + values + (3,),
    ]
