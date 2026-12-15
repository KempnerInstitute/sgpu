"""The class of a job row and the --class filter."""

import contextlib
import csv
import io
import json
import sqlite3
import types

import pytest

from sgpu.sweep import load_actions, load_store, query

from .conftest import judged_health

R1 = "2026-11-01T00:00:00Z"
FLAGS = ("qualified", "gpu_qualified", "cpu_qualified")


def _record(jobid):
    return dict(run_id=R1, observed_at=R1, partition="gpu", jobid=jobid,
                name="train", user="alice", account="lab", label="wasteful",
                verdict="wasteful", qualified=False, withheld="", summary="idle",
                window="180m", sweep_metrics={}, verdict_metrics=[], gpus_alloc=4)


ROWS = {"none": (0, 0, 0), "both": (1, 1, 0), "all": (0, 1, 0), "cpu": (0, 0, 1),
        "gpu_cpu": (0, 1, 1)}


@pytest.fixture
def store(tmp_path):
    path = str(tmp_path / "class.sqlite3")
    artifact = tmp_path / "class.jsonl"
    artifact.write_text("".join(json.dumps(_record(job)) + "\n" for job in ROWS))
    with contextlib.closing(load_store.connect(path)) as db:
        load_store.load_file(db, str(artifact))
        for job, flags in ROWS.items():
            db.execute("UPDATE job_observations SET qualified = ?, gpu_qualified = ?,"
                       " cpu_qualified = ? WHERE jobid = ?", flags + (job,))
        db.commit()
    handle = query.connect(path)
    yield handle
    handle.close()


@pytest.fixture
def older():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE job_observations (jobid TEXT, qualified INTEGER,"
               " gpu_qualified INTEGER)")
    db.executemany("INSERT INTO job_observations VALUES (?, ?, ?)",
                   [("w", 1, 1), ("g", 0, 1), ("n", 0, 0)])
    yield db
    db.close()


def _classes(db, sql):
    return dict(db.execute("SELECT o.jobid, %s FROM job_observations o" % sql).fetchall())


def _args(text):
    return types.SimpleNamespace(classes=text)


@pytest.mark.parametrize("flag, word", [("qualified", "wasteful"),
                                        ("gpu_qualified", "gpu-wasteful"),
                                        ("cpu_qualified", "cpu-wasteful")])
def test_class_of_each_flag(flag, word):
    assert query.row_class({flag: 1}) == word


def test_first_class_wins_for_two_flags():
    assert query.row_class({"qualified": 1, "gpu_qualified": 1}) == "wasteful"
    assert query.row_class({"gpu_qualified": 1, "cpu_qualified": 1}) == "gpu-wasteful"


def test_class_of_no_flag_is_empty():
    assert query.row_class({}) == ""
    assert query.row_class({flag: 0 for flag in FLAGS}) == ""


def test_wanted_classes_one_and_two():
    assert query.wanted_classes("cpu-wasteful") == ["cpu-wasteful"]
    assert query.wanted_classes("wasteful, gpu-wasteful") == ["wasteful", "gpu-wasteful"]
    assert query.wanted_classes("") == []


def test_unknown_class_is_refused_with_the_valid_words():
    with pytest.raises(query.settings.ConfigError) as caught:
        query.wanted_classes("wasteful,idle")
    text = str(caught.value)
    assert "idle" in text
    assert all(word in text for word in ("wasteful", "gpu-wasteful", "cpu-wasteful"))


def test_class_sql_matches_row_class(store):
    found = _classes(store, query.class_sql(store))
    assert found == {job: query.row_class(dict(zip(FLAGS, flags))) for job, flags in ROWS.items()}
    assert found["cpu"] == "cpu-wasteful" and found["none"] == ""


def test_class_sql_of_a_group(store):
    sql = "SELECT %s FROM job_observations o" % query.class_sql(store, aggregate=True)
    assert store.execute(sql).fetchone()[0] == "wasteful"


def test_filter_with_one_class(store):
    clause = query.class_clause(store, _args("cpu-wasteful"))
    rows = store.execute("SELECT o.jobid FROM job_observations o WHERE 1=1" + clause).fetchall()
    assert [row[0] for row in rows] == ["cpu"]


def test_filter_with_two_classes(store):
    clause = query.class_clause(store, _args("wasteful,gpu-wasteful"))
    rows = store.execute("SELECT o.jobid FROM job_observations o WHERE 1=1" + clause).fetchall()
    assert sorted(row[0] for row in rows) == ["all", "both", "gpu_cpu"]


def test_no_filter_keeps_every_row(store):
    assert query.class_clause(store, _args("")) == ""


def test_older_store_gives_the_classes_of_today(older):
    assert _classes(older, query.class_sql(older)) == {"w": "wasteful", "g": "gpu-wasteful", "n": ""}
    clause = query.class_clause(older, _args("cpu-wasteful"))
    assert older.execute("SELECT o.jobid FROM job_observations o WHERE 1=1" + clause).fetchall() == []


R2 = "2026-11-02T00:00:00Z"
COUNTS = {
    "cpu-good": "cpu_good_jobs",
    "cpu-bad": "cpu_bad_jobs",
    "cpu-wasteful": "cpu_qualified_jobs",
    "gpu-good": "gpu_good_jobs",
    "gpu-bad": "gpu_bad_jobs",
    "gpu-wasteful": "gpu_qualified_jobs",
    "good": "good_jobs",
    "bad": "bad_jobs",
    "wasteful": "qualified_jobs",
}


@pytest.fixture
def command_store(tmp_path):
    path = str(tmp_path / "commands.sqlite3")
    artifact = tmp_path / "commands.jsonl"
    rows = []
    for run in (R1, R2):
        for job in ("w", "g", "c", "n"):
            row = _record(job)
            row.update(run_id=run, observed_at=run)
            rows.append(row)
    artifact.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with contextlib.closing(load_store.connect(path)) as db:
        load_store.load_file(db, str(artifact))
        db.execute("UPDATE job_observations SET qualified = (jobid = 'w'),"
                   " gpu_qualified = (jobid IN ('w', 'g')), cpu_qualified = (jobid = 'c'),"
                   " job_kind = CASE jobid WHEN 'c' THEN 'cpu' ELSE 'gpu' END,"
                   " cpus_idle = 62, cpus_alloc = 64, gpus_idle = 3,"
                   " partition = CASE jobid WHEN 'c' THEN 'cpu' ELSE 'gpu' END,"
                   " user = CASE jobid WHEN 'c' THEN 'bob' ELSE 'alice' END")
        for run in (R1, R2):
            health = tmp_path / "health.json"
            health.write_text(json.dumps(judged_health(run_id=run, swept_at=run, partition="gpu")))
            load_actions.load_health(db, str(health))
        for value, column in enumerate(COUNTS.values(), 1):
            db.execute("UPDATE sweep_health SET %s = ? WHERE run_id = ?" % column, (value, R2))
        db.commit()
    return path


def _ask(path, argv):
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        code = query.main(["--db", path] + argv)
    return code, output.getvalue()


def _table(path, argv):
    code, output = _ask(path, argv + ["--csv"])
    assert code == 0
    return list(csv.DictReader(io.StringIO(output)))


def test_latest_text_classes(command_store):
    code, output = _ask(command_store, ["latest"])
    assert code == 0
    assert "class" in output.splitlines()[0].split()
    for job, word in (("w", "wasteful"), ("g", "gpu-wasteful"), ("c", "cpu-wasteful")):
        assert word in next(line.split() for line in output.splitlines() if job in line.split())


def test_latest_csv_classes(command_store):
    rows = _table(command_store, ["latest"])
    assert {row["jobid"]: row["class"] for row in rows} == {
        "w": "wasteful", "g": "gpu-wasteful", "c": "cpu-wasteful", "n": ""}


def test_latest_cpu_filter(command_store):
    assert [row["jobid"] for row in _table(command_store, ["latest", "--class", "cpu-wasteful"])] == ["c"]


def test_latest_two_class_filter(command_store):
    rows = _table(command_store, ["latest", "--class", "wasteful,gpu-wasteful"])
    assert {row["jobid"] for row in rows} == {"w", "g"}


def test_latest_unknown_class(command_store, capsys):
    code, _ = _ask(command_store, ["latest", "--class", "idle"])
    assert code == 2
    error = capsys.readouterr().err
    assert all(word in error for word in ("idle", "wasteful", "gpu-wasteful", "cpu-wasteful"))


def test_latest_min_has_no_class(command_store):
    assert "class" not in _table(command_store, ["latest", "--min"])[0]


def test_offenders_default_class(command_store):
    rows = _table(command_store, ["offenders", "--min-strikes", "1"])
    assert [(row["jobid"], row["class"]) for row in rows] == [("w", "wasteful")]


def test_offenders_cpu_class(command_store):
    rows = _table(command_store, ["offenders", "--class", "cpu-wasteful", "--min-strikes", "1"])
    assert [(row["jobid"], row["class"], row["strikes"]) for row in rows] == [
        ("c", "cpu-wasteful", "2")]


def test_offenders_gpu_class_excludes_combined(command_store):
    rows = _table(command_store, ["offenders", "--class", "gpu-wasteful", "--min-strikes", "1"])
    assert [row["jobid"] for row in rows] == ["g"]


def test_offenders_text_class(command_store):
    code, output = _ask(command_store, ["offenders"])
    assert code == 0
    assert "class" in output.splitlines()[0].split()
    assert "wasteful" in output


def test_users_class_totals(command_store):
    assert [row["user"] for row in _table(command_store, ["users"])] == ["alice"]
    rows = _table(command_store, ["users", "--class", "cpu-wasteful"])
    assert [(row["user"], row["confirmed_obs"]) for row in rows] == [("bob", "2")]


def test_partitions_class_totals(command_store):
    plain = {row["partition"]: row for row in _table(command_store, ["partitions"])}
    selected = {row["partition"]: row for row in
                _table(command_store, ["partitions", "--class", "cpu-wasteful"])}
    assert plain["gpu"]["confirmed"] == "2"
    assert selected["cpu"]["confirmed"] == "2"
    assert selected["gpu"]["confirmed"] == "0"
    assert {key: row["observations"] for key, row in plain.items()} == {
        key: row["observations"] for key, row in selected.items()}


def test_cpu_idle_units(command_store):
    rows = {row["jobid"]: row for row in _table(command_store, ["latest"])}
    assert rows["c"]["idle_gpus"] == "62/64 CPUs"
    assert rows["w"]["idle_gpus"] == "3/4"


def test_job_class_and_cpu_idle(command_store):
    rows = _table(command_store, ["job", "c"])
    assert len(rows) == 2
    assert all(row["class"] == "cpu-wasteful" and row["idle_gpus"] == "62/64 CPUs" for row in rows)


def test_partition_newest_class_counts(command_store):
    rows = _table(command_store, ["partitions", "--classes"])
    assert len(rows) == 1
    assert list(rows[0]) == ["partition", "swept_at", *COUNTS]
    assert rows[0]["swept_at"] == R2
    assert [rows[0][name] for name in COUNTS] == [str(value) for value in range(1, 10)]
    earlier = _table(command_store, ["partitions", "--classes", "--run", R1])
    assert earlier[0]["swept_at"] == R1


def test_partition_missing_class_counts(command_store):
    with contextlib.closing(sqlite3.connect(command_store)) as db, db:
        for column in COUNTS.values():
            db.execute("ALTER TABLE sweep_health DROP COLUMN %s" % column)
    rows = _table(command_store, ["partitions", "--classes"])
    assert all(rows[0][name] == "-" for name in COUNTS)


def test_partition_classes_refuses_filter(command_store):
    assert _ask(command_store, ["partitions", "--classes", "--class", "wasteful"])[0] == 2


@pytest.mark.parametrize("flag, value", [("--job", "1"), ("--user", "alice")])
def test_partition_classes_refuses_job_and_user(command_store, flag, value):
    assert _ask(command_store, ["partitions", "--classes", flag, value])[0] == 2


def test_partition_classes_refuses_jobids(command_store):
    assert _ask(command_store, ["partitions", "--classes", "--jobids"])[0] == 2


def test_older_command_store(command_store):
    with contextlib.closing(sqlite3.connect(command_store)) as db, db:
        db.execute("DROP INDEX IF EXISTS obs_cpu_qualified")
        for column in ("job_kind", "cpu_label", "cpu_verdict", "cpu_qualified",
                       "cpu_busy_cores", "cpus_idle", "cpu_idle_count", "cpu_idle_s"):
            db.execute("ALTER TABLE job_observations DROP COLUMN %s" % column)
    rows = {row["jobid"]: row["class"] for row in _table(command_store, ["latest"])}
    assert rows["w"] == "wasteful"
    assert rows["g"] == "gpu-wasteful"
    assert "cpu-wasteful" not in rows.values()
    for argv in (["offenders", "--min-strikes", "1"], ["users"], ["partitions"], ["job", "w"]):
        assert _table(command_store, argv)


def test_class_filtered_jobids(command_store):
    for command in ("latest", "offenders", "users", "partitions"):
        code, output = _ask(command_store, [command, "--class", "cpu-wasteful", "--jobids"])
        assert code == 0
        assert output.splitlines() == ["c"]


def test_full_and_hist_class_columns(command_store):
    assert {row["class"] for row in _table(command_store, ["latest", "--full"])} == {
        "", "wasteful", "gpu-wasteful", "cpu-wasteful"}
    code, output = _ask(command_store, ["hist", R2])
    assert code == 0
    assert "class" in output
