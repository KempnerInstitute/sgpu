import io
import math

from sgpu import _csvtable
from sgpu.scope import config, cpu, dcgm, report, select
from sgpu.scope import timeseries as ts
from sgpu.scope.report import RenderOptions
from sgpu.scope.running import Gpu
from sgpu.scope.timeseries import JobSeries

H200 = "NVIDIA H200"


def _job(jobid="1"):
    return JobSeries(jobid=jobid, user="alice",
                     gpus={"GPU-b": ("n2", "0", H200), "GPU-a": ("n1", "10", H200),
                           "GPU-c": ("n1", "2", "")},
                     gpu={"GPU-a": {1060: {"GPU%": 2.4}, 1000: {"GPU%": -0.1}},
                          "GPU-b": {1000: {"GPU%": None}},
                          "GPU-c": {1000: {"GPU%": math.nan}}},
                     host={"n1": {1000: {"CPU%": 7.25}}},
                     instanced=frozenset({"GPU-c"}))


def _finished(uuids=True):
    return ts.combined_table([_job()], [dcgm.spec_named("duty_dcgm")],
                             cpu.specs_named(["cpu"]), uuids=uuids)


def test_a_finished_table_keeps_each_reading_as_it_was_measured():
    table = _finished()
    assert table.headers == ["JOBID", "USER", "EPOCH", "TIME", "NODE", "GPU", "MODEL", "UUID",
                             "GPU%", "CPU%"]
    assert table.values == [("GPU%", 0), ("CPU%", 0)]
    rows = list(table.rows)
    assert [(row[4], row[5], row[2], row[7]) for row in rows] == [
        ("n1", "2", 1000, "MIG-GPU-c"), ("n1", "10", 1000, "GPU-a"),
        ("n1", "10", 1060, "GPU-a"), ("n2", "0", 1000, "GPU-b")]
    assert [row[8:] for row in rows[1:]] == [[-0.1, 7.25], [2.4, None], [None, None]]
    assert math.isnan(rows[0][8])


def test_a_card_with_no_sample_map_has_no_rows_rather_than_a_crash():
    job = JobSeries(jobid="1", user="alice",
                    gpus={"GPU-a": ("n1", "0", H200), "GPU-b": ("n1", "1", H200)},
                    gpu={"GPU-a": {1000: {"GPU%": 50.0}}})
    rows = list(ts.combined_table([job], [dcgm.spec_named("duty_dcgm")], [],
                                  uuids=True).rows)
    assert [(row[5], row[7]) for row in rows] == [("0", "GPU-a")]


def test_a_card_has_a_row_wherever_it_or_its_node_has_a_sample():
    job = JobSeries(jobid="1", user="alice", gpus={"GPU-a": ("n1", "0", H200)},
                    gpu={"GPU-a": {1000: {"GPU%": 2.0}, 1060: {"GPU%": 3.0}}},
                    host={"n1": {1060: {"CPU%": 5.0}, 1120: {"CPU%": 25.0}}})
    rows = list(ts.combined_table([job], [dcgm.spec_named("duty_dcgm")],
                                  cpu.specs_named(["cpu"]), uuids=False, breaks=True).rows)
    assert [(row[2], row[8:]) for row in rows] == [
        (1000, [2.0, None]), (1060, [3.0, 5.0]), (1120, [None, 25.0])]


def test_a_table_without_uuids_has_no_uuid_column():
    table = _finished(uuids=False)
    assert "UUID" not in table.headers
    assert all(len(row) == len(table.headers) for row in table.rows)


def test_a_finished_table_reads_its_jobs_only_as_its_rows_are_read():
    read = []

    def jobs():
        for jobid in ("1", "2"):
            read.append(jobid)
            yield _job(jobid)

    table = ts.combined_table(jobs(), [dcgm.spec_named("duty_dcgm")], [], uuids=False)
    assert read == []
    assert next(iter(table.rows))[0] == "1"
    assert read == ["1"]


def _written(write, *args) -> list[dict]:
    out = io.StringIO()
    write(*args, out=out)
    return _csvtable.read(out.getvalue().splitlines())[1]


def test_a_series_csv_writes_an_unknown_reading_as_nan_and_a_missing_one_blank():
    options = RenderOptions(csv=True, header=True, cgroup_specs=cpu.specs_named(["cpu"]))
    specs = [dcgm.spec_named("duty_dcgm")]
    combined = _written(report.combined_timeseries, [_job()], specs, options)
    assert [(row["GPU"], row["GPU%"], row["CPU%"]) for row in combined] == [
        ("2", "nan", "7"), ("10", "0", "7"), ("10", "2", ""), ("0", "", "")]
    gpu_only = _written(report.dcgm_timeseries, [_job()], specs, options)
    assert [(row["GPU"], row["GPU%"]) for row in gpu_only] == [
        ("2", "nan"), ("10", "0"), ("10", "2"), ("0", "")]
    host = JobSeries(jobid="1", user="alice", hosts=("n1",),
                     host={"n1": {1000: {"CPU%": math.inf}, 1060: {"CPU%": 7.25},
                                  1120: {"CPU%": None}}})
    host_only = _written(report.cpu_timeseries, [host], options)
    assert [row["CPU%"] for row in host_only] == ["nan", "7", ""]
    running = _written(report.running_timeseries, {1: {"jobid": "10", "user": "alice"}},
                       {"GPU-a": {1000: {"duty_dcgm": math.nan}, 1060: {"duty_dcgm": 3.0},
                                  1120: {}}},
                       {"GPU-a": Gpu("GPU-a", 1, "n1", 0, "GPU 0", H200)}, specs, options)
    assert [row["GPU%"] for row in running] == ["nan", "3", ""]


def test_records_carry_numbers_and_name_samples_as_text():
    records = _finished().records()
    first = records[1]
    assert first["EPOCH"] == 1000 and first["GPU%"] == -0.1 and first["CPU%"] == 7.25
    assert (first["JOBID"], first["NODE"], first["GPU"], first["UUID"]) == ("1", "n1", "10",
                                                                         "GPU-a")
    assert records[0]["MODEL"] == "" and records[3]["GPU%"] is None


def test_records_spell_an_identifier_that_is_not_text_as_a_csv_would():
    table = ts.SeriesTable(["JOBID", "EPOCH", "GPU", "MODEL"], [("GPU%", 0)],
                           [[7, 1000, 0, None, 1.5]])
    assert table.records() == [{"JOBID": "7", "EPOCH": 1000, "GPU": "0", "MODEL": "",
                                "GPU%": 1.5}]


def test_a_running_table_works_out_derived_columns_and_skips_jobs_without_cards():
    jobs = {2: {"jobid": "20", "user": "bob"}, 1: {"jobid": "10", "user": "alice"},
            3: {"jobid": "30"}}
    gpus = {"GPU-a": Gpu("GPU-a", 1, "n1", 0, "GPU 0", H200),
            "GPU-b": Gpu("GPU-b", 2, "n2", 1, "GPU 1", H200)}
    samples = {"GPU-a": {1000: {"duty_dcgm": 1.5, "mem": 20.0, "memtot": 80.0}},
               "GPU-b": {1060: {"duty_dcgm": 88.0, "mem": 40.0, "memtot": 0.0}}}
    collected = {1: JobSeries(jobid="10", user="alice", hosts=("n1",),
                              host={"n1": {1000: {"CPU%": 3.5}}})}
    specs = [dcgm.spec_named(name) for name in ("duty_dcgm", "mem", "memtot")]
    table = ts.running_combined_table(jobs, samples, gpus, specs, collected,
                                      cpu.specs_named(["cpu"]))
    assert table.headers == ["JOBID", "USER", "EPOCH", "TIME", "NODE", "GPU", "MODEL", "GPU%",
                             "GMEM_GB", "GMEM%", "CPU%"]
    rows = list(table.rows)
    assert [row[:3] + row[4:] for row in rows] == [
        ["10", "alice", 1000, "n1", "0", H200, 1.5, 20.0, 25.0, 3.5],
        ["20", "bob", 1060, "n2", "1", H200, 88.0, 40.0, None, None]]


def _measured(monkeypatch, jobs, gpus):
    monkeypatch.setattr(select, "fetch_jobs", lambda selection, timeout: dict(jobs))
    monkeypatch.setattr(select, "client_from_config", lambda cfg, timeout=None: object())
    monkeypatch.setattr(select, "discover_gpus", lambda client, jobs, timeout: dict(gpus))
    monkeypatch.setattr(select, "collect_timeseries", lambda *args, **kwargs: {
        "GPU-a": {1000: {"duty_dcgm": 2.4}}} if gpus else {})
    monkeypatch.setattr(select.timeseries, "running_host", lambda *args, **kwargs: {})
    return select.measure_timeseries(select.Request(mode=select.RUNNING, user="alice"),
                                     config.get_config(), None, 1,
                                     [dcgm.spec_named("duty_dcgm")], None,
                                     window=3600, host_specs=[])


def test_a_measurement_of_running_jobs_holds_their_readings_and_runtimes(monkeypatch):
    found = _measured(monkeypatch, {1: {"jobid": "10", "user": "alice", "elapsed_seconds": 60}},
                      {"GPU-a": Gpu("GPU-a", 1, "n1", 0, "GPU 0", H200)})
    assert (found.columns[-1], found.metrics) == ("GPU%", ["GPU%"])
    assert [(row["JOBID"], row["EPOCH"], row["GPU%"]) for row in found.rows] == [("10", 1000, 2.4)]
    assert found.runtimes["10"].elapsed == 60


def test_a_measurement_without_a_sample_is_none(monkeypatch):
    assert _measured(monkeypatch, {}, {}) is None
    assert _measured(monkeypatch, {1: {"jobid": "10", "user": "alice"}}, {}) is None
