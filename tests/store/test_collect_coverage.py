import contextlib

import pytest

from sgpu.scope import dcgm, store
from sgpu.scope.prometheus import PrometheusClient
from sgpu.scope.slurm import JobRecord
from sgpu.store import cli, collect

AUGUST = 1_785_542_400

CARDS = (("GPU-a", "n1", "0", 1), ("GPU-b", "n1", "1", 2), ("GPU-c", "n2", "0", 3))


def _labels(uuid, node, minor):
    return {"UUID": uuid, "host": node, "gpu": minor, "modelName": "NVIDIA H200"}


class _Answer:
    def __init__(self, result, kind="vector"):
        self.result, self.kind = result, kind

    def json(self):
        return {"status": "success", "data": {"resultType": self.kind, "result": self.result}}


class _Prometheus(PrometheusClient):
    """Three cards on two nodes. A range query returns every Nth stamp of each card's series,
    N being the card's last field, and a query over a window gives each card a figure."""

    def __init__(self):
        super().__init__("http://prometheus.invalid", 60, 5)

    def _get(self, path, params, timeout):
        if path.endswith("query_range"):
            stamps = range(int(params["start"]), int(params["end"]) + 1, int(params["step"]))
            return _Answer([{"metric": _labels(uuid, node, minor),
                             "values": [[t, "50"] for t in stamps][::every]}
                            for uuid, node, minor, every in CARDS], "matrix")
        query = params["query"]
        if "timestamp(" in query:
            value = [params["time"], str(params["time"])]
        elif 'UUID=~"' in query and dcgm.NAME_LABEL not in query:
            value = [params["time"], "0.5"]
        else:
            return _Answer([])
        return _Answer([{"metric": _labels(uuid, node, minor), "value": value}
                        for uuid, node, minor, _every in CARDS])


RECORD = JobRecord(jobid="42", state="COMPLETED", name="train", runtime="", nodes="2", gpus=3,
                   stats={}, start=AUGUST, end=AUGUST + 3600, duration=3600, jobid_raw="42",
                   cluster="", user="alice", account="kempner_lab", partition="kempner")


@pytest.fixture
def collected(tmp_path, monkeypatch):
    """The shard a collect of one three-card run wrote, with sacct and Prometheus faked."""
    def runs_ending_in(began, ended, partitions, timeout, report_failures=False):
        found = [RECORD] if began <= RECORD.end <= ended else []
        return (found, 0) if report_failures else found

    monkeypatch.setattr(collect, "runs_ending_in", runs_ending_in)
    monkeypatch.setattr(collect, "runs_of_jobs", lambda jobids, timeout, **_kw: (
        [RECORD] if RECORD.jobid_raw in jobids else []))
    endpoint = _Prometheus()
    monkeypatch.setattr("sgpu.scope.prometheus.client_from_config",
                        lambda cfg, timeout: endpoint)
    archive = tmp_path / "archive"
    archive.mkdir()
    assert cli.main(["collect", "--store", str(archive), "--month", "2026-08"]) == 0
    return archive / "series-2026-08.sqlite3"


def _read(shard, sql):
    with contextlib.closing(store.connect(str(shard), read_only=True)) as db:
        return db.execute(sql).fetchall()


def test_a_collected_run_keeps_the_coverage_behind_each_card_and_node_figure(collected):
    cards = {uuid: (node, minor) for uuid, node, minor in _read(
        collected, "SELECT uuid, node, minor FROM archived_gpus")}
    assert cards == {"GPU-a": ("n1", "0"), "GPU-b": ("n1", "1"), "GPU-c": ("n2", "0")}
    held = {(uuid, metric): (arrived, expected) for uuid, metric, arrived, expected in _read(
        collected, "SELECT uuid, metric, arrived, expected FROM gpu_scrapes")}
    figures = {(level, unit, metric): (samples, expected)
               for level, unit, metric, samples, expected in _read(
                   collected, "SELECT level, unit, metric, samples, expected FROM job_metrics "
                              "WHERE level IN ('gpu', 'node')")}
    assert held[("GPU-a", "smact")] == (61, 61)
    assert held[("GPU-b", "smact")] == (31, 61)
    assert held[("GPU-c", "smact")] == (21, 61)
    assert figures[("gpu", "n1/1", "smact")] == (31, 61)
    assert figures[("node", "n1", "smact")] == (92, 122)
    assert figures[("node", "n2", "smact")] == (21, 61)
    by_place = {store.card_place(*place): uuid for uuid, place in cards.items()}
    gpu = [key for key in figures if key[0] == "gpu"]
    nodes = [key for key in figures if key[0] == "node"]
    assert gpu and nodes
    for level, unit, metric in gpu:
        assert figures[(level, unit, metric)] == held.get((by_place[unit], metric), (0, 0)), (
            unit, metric)
    for level, unit, metric in nodes:
        mine = [held.get((uuid, metric), (0, 0)) for uuid, (node, _minor) in cards.items()
                if node == unit]
        assert figures[(level, unit, metric)] == (sum(a for a, _e in mine),
                                                  sum(e for _a, e in mine)), (unit, metric)


EMPTY_NODES = ("SELECT jobid_raw FROM job_metrics WHERE level = 'node' "
               "GROUP BY cluster, jobid_raw, run_start HAVING MAX(samples) = 0")


def test_a_run_an_earlier_collector_left_without_coverage_is_repaired_by_collecting_it_again(
        collected, tmp_path):
    with contextlib.closing(store.connect(str(collected))) as db, db:
        db.execute("UPDATE job_metrics SET samples = 0, expected = 0, total = NULL, min = NULL, "
                   "max = NULL, value_first = NULL, value_last = NULL, first_stamp = NULL, "
                   "last_stamp = NULL WHERE level IN ('gpu', 'node')")
    assert _read(collected, EMPTY_NODES) == [(42,)]
    jobs = tmp_path / "jobs.txt"
    jobs.write_text("\n".join(str(row[0]) for row in _read(collected, EMPTY_NODES)) + "\n")
    parts = tmp_path / "parts"
    parts.mkdir()
    part = parts / "01-2026-08-1.sqlite3"
    assert cli.main(["collect", "--jobs", str(jobs), "--month", "2026-08",
                     "--out", str(part)]) == 0
    assert cli.main(["merge", "--parts", str(parts), "--into", str(collected.parent)]) == 0
    assert _read(collected, EMPTY_NODES) == []
    assert _read(collected, "SELECT samples, expected FROM job_metrics WHERE level = 'node' "
                            "AND unit = 'n1' AND metric = 'smact'") == [(92, 122)]


EARLIER = "2026-08-02T00:00:00Z"


class _WithoutSamples(PrometheusClient):
    """No GPU samples for any run; the join has a sample at a run's start when ``held``."""

    def __init__(self, held):
        super().__init__("http://prometheus.invalid", 60, 5)
        self.held = held

    def _get(self, path, params, timeout):
        if path.endswith("query_range"):
            return _Answer([], "matrix")
        if params["query"].startswith("count(") and self.held:
            return _Answer([{"metric": {}, "value": [params["time"], "3"]}])
        return _Answer([])


def _repair(collected, tmp_path, monkeypatch, held):
    """Collect run 42 again into a part from an endpoint without its samples, and merge it."""
    with contextlib.closing(store.connect(str(collected))) as db, db:
        db.execute("UPDATE archived_jobs SET series_at = ?", (EARLIER,))
    monkeypatch.setattr("sgpu.scope.prometheus.client_from_config",
                        lambda cfg, timeout: _WithoutSamples(held))
    jobs = tmp_path / "jobs.txt"
    jobs.write_text("42\n")
    parts = tmp_path / "parts"
    parts.mkdir()
    assert cli.main(["collect", "--jobs", str(jobs), "--month", "2026-08",
                     "--out", str(parts / "01-2026-08-1.sqlite3")]) == 0
    assert cli.main(["merge", "--parts", str(parts), "--into", str(collected.parent)]) == 0


def _rows(shard):
    return {table: _read(shard, "SELECT COUNT(*) FROM %s" % table)[0][0]
            for table in ("archived_gpus", "archived_nodes", "gpu_scrapes", "job_metrics")}


def test_a_repair_that_finds_a_run_empty_while_prometheus_holds_it_deletes_its_samples(
        collected, tmp_path, monkeypatch, capsys):
    assert _rows(collected)["gpu_scrapes"] > 0
    _repair(collected, tmp_path, monkeypatch, held=True)
    assert set(_rows(collected).values()) == {0}, (
        "the repair looks complete but the archive still serves the samples it replaced")
    assert _read(collected, "SELECT series_at FROM archived_jobs") != [(EARLIER,)]
    assert "1 run(s) had their stored samples deleted" in capsys.readouterr().out


def test_a_repair_that_finds_a_run_past_retention_keeps_its_samples_and_their_time(
        collected, tmp_path, monkeypatch, capsys):
    before = _rows(collected)
    _repair(collected, tmp_path, monkeypatch, held=False)
    assert _rows(collected) == before
    assert _read(collected, "SELECT series_at FROM archived_jobs") == [(EARLIER,)], (
        "the kept samples were credited to the repair that found none")
    assert "1 run(s) kept their stored samples" in capsys.readouterr().out
    [(expired_at,)] = _read(collected, "SELECT expired_at FROM archived_jobs")
    assert expired_at not in ("", EARLIER)
