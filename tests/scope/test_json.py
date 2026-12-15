import csv
import dataclasses
import io
import json
import sys

import pytest

from sgpu.scope import cli, limits
from sgpu.scope import config as config_module
from sgpu.scope import select as select_mod
from sgpu.scope.dcgm import NAME_LABEL, specs_named
from sgpu.scope.units import unit_of

from .test_cli import _fake_ts, _forbid_prometheus, _idle_ts_rows, _patch_sacct, _ts_rows
from .test_dcgm_collection import Client

KEYS = ["schema", "command", "selection", "level", "columns", "rows", "totals",
        "excluded", "partial", "missing_range", "warnings"]


@pytest.mark.parametrize("count", [1, 3])
def test_temperature_stat_does_not_change_json(count):
    from sgpu.scope.dcgm import specs_named
    from sgpu.scope.jsonout import table_document
    from sgpu.scope.models import JobRow
    from sgpu.scope.report import RenderOptions, SummaryRenderer

    jobs = {str(i): JobRow(str(i), found=True, gpus=i + 1,
                          measured={"TEMP_C": 60 + i, "TEMPmax_C": 70 + i})
            for i in range(count)}
    out = io.StringIO()
    renderer = SummaryRenderer(
        [], RenderOptions(view="all", show_dcgm=True, csv=True, json=True), out,
        specs=specs_named(["temp", "tempmax"]))
    renderer.add(list(jobs.values()))
    renderer.finish()
    text = out.getvalue()
    assert "StatTEMP_C," in text
    before = "\n".join(line for line in text.splitlines() if not line.startswith("StatTEMP_C,"))
    doc = table_document(text, jobs, {}, "job", [], {}, False, None, [])
    assert doc == table_document(before, jobs, {}, "job", [], {}, False, None, [])
    assert len(doc["rows"]) == count
    for row in doc["rows"]:
        assert row["values"]["TEMP_C"] == jobs[row["jobid"]].measured["TEMP_C"]
        assert row["values"]["TEMPmax_C"] == jobs[row["jobid"]].measured["TEMPmax_C"]
    if count == 1:
        assert doc["totals"] is None
    else:
        assert doc["totals"]["TEMP_C"] == float(renderer.pooled_row()["TEMP_C"])
        assert doc["totals"]["TEMPmax_C"] == float(renderer.pooled_row()["TEMPmax_C"])


def _expected(header, cell):
    """The JSON values that one CSV cell gives, by header."""
    if cell in ("", "-"):
        return {header: None}
    used, _, total = cell.partition("/")
    out = {header: float(used.removesuffix("%").removesuffix("GB"))}
    if total:
        out[header + "_TOTAL"] = float(total.removesuffix("GB"))
    return out


@pytest.mark.parametrize("count,flag,level", [
    (1, None, "job"), (2, None, "job"),
    (1, "--per-gpu", "gpu"), (1, "--per-node", "node"),
])
def test_json_matches_csv(monkeypatch, capsys, gpu_record, count, flag, level):
    records = {"100": gpu_record}
    if count == 2:
        records["101"] = dataclasses.replace(gpu_record, jobid="101", jobid_raw="101")
    _patch_sacct(monkeypatch, records)
    asked = _forbid_prometheus(monkeypatch)
    argv = ["finished", "--no-dcgm", "--min-elapsed", "0s"]
    if flag:
        argv.append(flag)
    cli.main(argv + ["--csv"])
    cells = list(csv.reader(io.StringIO(capsys.readouterr().out)))
    index = next(i for i, row in enumerate(cells) if row and row[0] == "JOBID")
    headers = cells[index]
    data = [row for row in cells[index + 1:] if row and row[0] in records]
    cli.main(argv + ["--json"])
    doc = json.loads(capsys.readouterr().out)
    assert list(doc) == KEYS
    assert doc["schema"] == "sgpu.scope/1"
    assert doc["command"] == argv + ["--json"]
    assert doc["level"] == level
    assert len(doc["rows"]) == len(data) > 0
    assert [column["name"] for column in doc["columns"]] == headers
    assert doc["selection"] == dict(cells[:index])
    for row, raw in zip(doc["rows"], data):
        for header, cell in zip(headers, raw):
            if unit_of(header):
                for key, value in _expected(header, cell).items():
                    assert row["values"][key] == value
            else:
                assert row["fields"][header] == cell
        record = records[row["jobid"]]
        assert (row["start"], row["end"], row["elapsed_s"]) == (
            record.start, record.end, record.duration)
        if level != "job":
            assert "grade" not in row and "grade_metrics" not in row
    assert (doc["totals"] is not None) == (count == 2 and level == "job")
    if doc["totals"]:
        used = next(row for row in cells[index + 1:] if row[0].startswith("Used"))
        for header, cell in zip(headers, used):
            expected = _expected(header, cell) if unit_of(header) else {header: cell}
            for key, value in expected.items():
                assert doc["totals"][key] == value
    if level == "job":
        category = doc["rows"][0]["grade"]
        assert category is not None and doc["rows"][0]["grade_metrics"]
        cli.main(argv + ["--json", "--category", category.replace(" ", "-")])
        filtered = json.loads(capsys.readouterr().out)
        assert filtered["rows"][0]["grade"] == category
    assert asked == []


@pytest.mark.parametrize("flag", [
    "--csv", "--plot-ts", "--plot-ts-overlay", "--eff", "--group", "--ts",
])
def test_json_refuses_other_output_modes(flag, capsys):
    stderr = sys.stderr
    with pytest.raises(SystemExit) as exc:
        cli.main(["100", "--json", flag])
    captured = capsys.readouterr()
    assert exc.value.code == 2
    assert captured.out == ""
    assert "--json" in captured.err and flag in captured.err and "drop" in captured.err
    assert sys.stderr is stderr


def test_json_captures_notes_and_ignores_noheader(monkeypatch, capsys, gpu_record):
    _patch_sacct(monkeypatch, {"100": gpu_record})
    _forbid_prometheus(monkeypatch)
    stderr = sys.stderr
    cli.main(["100", "--json", "--no-dcgm", "--step", "30", "--noheader"])
    captured = capsys.readouterr()
    doc = json.loads(captured.out)
    assert "--step" in captured.err
    assert captured.err.splitlines() == doc["warnings"]
    assert doc["columns"] and doc["selection"]
    assert sys.stderr is stderr


def test_json_invalid_values_warn_once_and_remain_strict(capsys):
    from sgpu.scope.jsonout import table_document
    from sgpu.scope.models import JobRow

    warnings = []
    doc = table_document("JOBID,CPU%,MEM%,STATE\n1,oops,-,COMPLETED\n1,nan,,COMPLETED\n",
                         {"1": JobRow("1")}, {}, "job", [], {}, False, None, warnings)
    assert all(row["values"] == {"CPU%": None, "MEM%": None} for row in doc["rows"])
    assert doc["rows"][0]["grade"] is None
    assert doc["rows"][0]["grade_metrics"] == []
    assert len(warnings) == 1 and "CPU%" in warnings[0]
    assert capsys.readouterr().err.strip() == warnings[0]
    json.dumps(doc, allow_nan=False)


def test_json_limit_still_emits_document(monkeypatch, capsys, gpu_record):
    def stopped(*args, **kw):
        limit = limits.current()
        limit._end = limit._clock() - 1
        limit.leave_out(2)
        return select_mod.Resolved(context=[], folded=True,
                                   chunks=[(["100"], {"100": gpu_record}, {})])

    monkeypatch.setattr(cli, "resolve", stopped)
    stderr = sys.stderr
    with pytest.raises(SystemExit) as exc:
        cli.main(["finished", "--no-dcgm", "--json", "--max-time", "10m"])
    captured = capsys.readouterr()
    doc = json.loads(captured.out)
    assert exc.value.code == 3
    assert doc["partial"] is True
    assert doc["rows"]
    assert doc["excluded"]["not_measured"] == 2
    assert doc["missing_range"] in captured.err
    assert all(line in doc["warnings"] for line in doc["missing_range"].splitlines())
    assert sys.stderr is stderr


@pytest.mark.parametrize("level", ["job", "gpu"])
@pytest.mark.parametrize("jobids", [("100",), ("100", "101")])
def test_json_stats_matches_csv(monkeypatch, capsys, level, jobids):
    _fake_ts(monkeypatch, _ts_rows(jobids=jobids))
    argv = list(jobids) + ["--ts", "1h", "--stats", level]
    cli.main(argv + ["--csv"])
    reader = csv.DictReader(io.StringIO(capsys.readouterr().out))
    raw = list(reader)
    headers = reader.fieldnames
    cli.main(argv + ["--json"])
    captured = capsys.readouterr()
    doc = json.loads(captured.out)
    assert list(doc) == KEYS
    assert doc["schema"] == "sgpu.scope/1"
    assert doc["command"] == argv + ["--json"]
    assert doc["level"] == "stats"
    assert doc["warnings"] == captured.err.splitlines()
    assert [c["name"] for c in doc["columns"]] == headers
    assert [c["unit"] for c in doc["columns"]] == [unit_of(h) for h in headers]
    assert len(doc["rows"]) == len(raw) > 0
    for row, cells in zip(doc["rows"], raw):
        lead = headers[:headers.index("METRIC")]
        expected = {"fields": {h: cells[h] for h in lead}, "metric": cells["METRIC"],
                    "unit": unit_of(cells["METRIC"]), "n": int(cells["N"])}
        expected.update((h.lower(), float(cells[h])) for h in ("MIN", "MEAN", "MAX", "LAST"))
        if "JOBID" in cells:
            expected["jobid"] = cells["JOBID"]
        if "NODE:GPU" in cells:
            expected["node"], expected["gpu"] = cells["NODE:GPU"].rsplit(":", 1)
        assert row == expected
        assert type(row["n"]) is int


@pytest.mark.parametrize("body", [_idle_ts_rows("100"), _ts_rows(gpus=("0",))],
                         ids=["idle", "working"])
def test_json_verify_matches_csv(monkeypatch, capsys, body):
    _fake_ts(monkeypatch, body)
    argv = ["100", "--verify"]
    cli.main(argv + ["--csv"])
    raw = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    cli.main(argv + ["--json"])
    captured = capsys.readouterr()
    doc = json.loads(captured.out)
    assert list(doc) == KEYS + ["verdict", "label", "withheld", "sources", "figures"]
    assert doc["schema"] == "sgpu.scope/1"
    assert doc["command"] == argv + ["--json"]
    assert doc["level"] == "verify"
    assert doc["rows"] == doc["columns"] == []
    assert len(doc["figures"]) == len(raw) > 0
    assert doc["warnings"] == captured.err.splitlines()
    text = ("JOBID", "USER", "NODE", "GPU", "METRIC", "MODEL", "SHAPE")
    integers = ("N", "EXPECTED", "IDLEMAX_S", "IDLE_S", "ACTIVE_S", "MISSING_S", "WENT_IDLE")
    floats = ("MIN", "MAX", "SWING", "BELOW")
    for figure, cells in zip(doc["figures"], raw):
        assert doc["verdict"] == cells["VERDICT"]
        expected = {h.lower(): cells[h] or None for h in text}
        expected.update((h.lower(), int(cells[h]) if cells[h] else None) for h in integers)
        expected.update((h.lower(), float(cells[h]) if cells[h] else None) for h in floats)
        expected["flags"] = cells["FLAGS"].split()
        expected["rungs"] = {h: float(cell) if cell else None for h, cell in cells.items()
                             if h not in text + integers + floats + ("FLAGS", "VERDICT")}
        assert figure == expected
    assert all(list(source) == ["source", "columns", "via"] for source in doc["sources"])
    cli.main(argv)
    rendered = capsys.readouterr().out
    source_lines = [
        "  %s <- %s%s" % (" ".join(source["columns"]), source["source"],
                          " (%s)" % source["via"] if source["via"] else "")
        for source in doc["sources"]
    ]
    assert source_lines
    assert source_lines == [line for line in rendered.splitlines() if " <- " in line]


def test_json_full_verify_is_refused(capsys):
    stderr = sys.stderr
    with pytest.raises(SystemExit) as exc:
        cli.main(["100", "--json", "--full", "--verify"])
    captured = capsys.readouterr()
    assert exc.value.code == 2
    assert captured.out == ""
    assert "the JSON document already holds every figure of the verdict; drop --full" in captured.err
    assert sys.stderr is stderr


@pytest.mark.parametrize("mode", [["--ts", "1h"], ["--ts", "1h", "--eff"]])
def test_json_plain_and_eff_series_are_refused(capsys, mode):
    stderr = sys.stderr
    with pytest.raises(SystemExit) as exc:
        cli.main(["100", "--json"] + mode)
    captured = capsys.readouterr()
    assert exc.value.code == 2
    assert captured.out == ""
    assert "--json" in captured.err and "drop" in captured.err
    assert sys.stderr is stderr


def test_json_collection_error_restores_stderr(monkeypatch, capsys):
    from sgpu.scope.errors import ScopeError

    def failed(*args, **kwargs):
        raise ScopeError("fake collection failure")

    monkeypatch.setattr(cli, "resolve", failed)
    stderr = sys.stderr
    with pytest.raises(SystemExit) as exc:
        cli.main(["100", "--json"])
    captured = capsys.readouterr()
    assert exc.value.code == 1
    assert captured.out == ""
    assert "fake collection failure" in captured.err
    assert sys.stderr is stderr


def test_json_only_memory_pairs_are_split(capsys):
    from sgpu.scope.jsonout import table_document
    from sgpu.scope.models import JobRow

    warnings = []
    doc = table_document("JOBID,CPU-MEM,GPU-MEM,POWER_W,STATE\n"
                         "1,8GB/16GB,4GB/8GB,1/2,RUNNING/COMPLETED\n",
                         {"1": JobRow("1")}, {}, "job", [], {}, False, None, warnings)
    assert doc["rows"][0]["values"] == {
        "CPU-MEM": 8, "CPU-MEM_TOTAL": 16, "GPU-MEM": 4, "GPU-MEM_TOTAL": 8, "POWER_W": None}
    assert doc["rows"][0]["fields"]["STATE"] == "RUNNING/COMPLETED"
    assert len(warnings) == 1 and "POWER_W" in warnings[0]
    assert capsys.readouterr().err.strip() == warnings[0]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_json_stats_nonfinite_reading_is_null(capsys, value):
    from sgpu.scope.jsonout import stats_document

    warnings = []
    doc = stats_document(("JOBID",), [(("100",), "SM_ACT%", 1, value, value, value, value, "")],
                         [], warnings)
    assert all(doc["rows"][0][key] is None for key in ("min", "mean", "max", "last"))
    assert len(warnings) == 1 and "SM_ACT%" in warnings[0]
    assert capsys.readouterr().err.strip() == warnings[0]
    json.dumps(doc, allow_nan=False)


def test_json_verify_nonfinite_figures_are_null(monkeypatch, capsys):
    from sgpu.scope.jsonout import verify_document

    _fake_ts(monkeypatch, _ts_rows(gpus=("0",)))
    original = cli.jsonout.verify_document
    held = []

    def capture(data, verdict, argv, warnings):
        held.append(data)
        return original(data, verdict, argv, warnings)

    monkeypatch.setattr(cli.jsonout, "verify_document", capture)
    cli.main(["100", "--verify", "--json"])
    capsys.readouterr()
    data = held[0]
    figure = dataclasses.replace(data.figures[0], low=float("nan"), peak=float("inf"),
                                  swing=-float("inf"), share=float("nan"),
                                  means=[float("nan")] * len(data.rungs))
    warnings = []
    doc = verify_document(dataclasses.replace(data, figures=[figure]), None, [], warnings)
    assert all(doc["figures"][0][key] is None for key in ("min", "max", "swing", "below"))
    assert all(value is None for value in doc["figures"][0]["rungs"].values())
    assert len(warnings) == 1 and figure.metric in warnings[0]
    assert capsys.readouterr().err.strip() == warnings[0]
    json.dumps(doc, allow_nan=False)


def _csv_and_json(argv, capsys):
    """The CSV header, the CSV job rows and the JSON document of one command, checked cell by cell."""
    cli.main(argv + ["--csv"])
    cells = list(csv.reader(io.StringIO(capsys.readouterr().out)))
    index = next(i for i, row in enumerate(cells) if row and row[0] == "JOBID")
    headers = cells[index]
    raw = [row for row in cells[index + 1:] if row and row[0].isdigit()]
    cli.main(argv + ["--json"])
    doc = json.loads(capsys.readouterr().out)
    assert len(doc["rows"]) == len(raw)
    for row, line in zip(doc["rows"], raw):
        for header, cell in zip(headers, line):
            if unit_of(header):
                for key, value in _expected(header, cell).items():
                    assert row["values"][key] == value
            else:
                assert row["fields"][header] == cell
    return headers, raw, doc


def test_json_gpu_metrics_match_csv(monkeypatch, capsys, gpu_record):
    cfg = config_module.get_config()
    config_module.set_config(dataclasses.replace(
        cfg, metrics=dataclasses.replace(
            cfg.metrics, extended=tuple(specs_named(["smact", "fbused", "memtemp", "nvlink"])))))
    node = gpu_record.stats["nodes"]["node01"]
    one_card = dict(node, **{key: {"0": node[key]["0"]} for key in
                             ("gpu_utilization", "gpu_used_memory", "gpu_total_memory")})
    gddr = dataclasses.replace(gpu_record, jobid="101", jobid_raw="101", gpus=1,
                               stats=dict(gpu_record.stats, nodes={"node01": one_card}))
    _patch_sacct(monkeypatch, {"100": gpu_record, "101": gddr})
    cards = {
        "UUID-A": ("100", {"host": "node01", "gpu": "0", "modelName": "NVIDIA H100"}),
        "UUID-B": ("100", {"host": "node01", "gpu": "1", "modelName": "NVIDIA H100"}),
        "UUID-C": ("101", {"host": "node01", "gpu": "0", "modelName": "NVIDIA RTX 4090"}),
    }
    readings = {
        "DCGM_FI_PROF_SM_ACTIVE": {"UUID-A": 0.5, "UUID-B": 0.8, "UUID-C": 0.2},
        "DCGM_FI_DEV_FB_USED": {"UUID-A": 8192, "UUID-B": 16384, "UUID-C": 4096},
        "DCGM_FI_DEV_MEMORY_TEMP": {"UUID-A": 50, "UUID-B": 60, "UUID-C": 0},
        "DCGM_FI_DEV_NVLINK_BANDWIDTH_TOTAL": {"UUID-A": 1000, "UUID-B": 2000, "UUID-C": 0},
    }

    def owned(job):
        return [dict(card, UUID=uuid) for uuid, (owner, card) in cards.items() if owner == job]

    def answer(query):
        if query.startswith("max_over_time(timestamp("):
            job = query.rsplit("== ", 1)[1].split(")", 1)[0]
            return [{"metric": card, "value": [gpu_record.end, job]} for card in owned(job)]
        if NAME_LABEL in query:
            return RuntimeError("label_replace is not supported")
        metric = next((name for name in readings if name in query), None)
        if metric is None:
            return []
        return [{"metric": {"UUID": uuid}, "value": [0, str(value)]}
                for uuid, value in readings[metric].items() if uuid in query]

    class GpuClient(Client):
        def query_range(self, query, start, end, step, timeout=None):
            if "nvidia_gpu_jobId" not in query:
                return []
            return [{"metric": card, "values": [[gpu_record.end, job]]}
                    for job in ("100", "101") for card in owned(job)]

    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, timeout: GpuClient(answer))
    headers, raw, doc = _csv_and_json(["100", "101", "--all-metrics"], capsys)
    assert {"NVLINK_MBs", "MEMTEMP_C", "FB_USED_GB"} <= set(headers)
    by_job = {row["fields"]["JOBID"]: row["values"] for row in doc["rows"]}
    for line in raw:
        assert by_job[line[0]]["NVLINK_MBs"] == float(line[headers.index("NVLINK_MBs")])
    assert by_job["100"]["MEMTEMP_C"] == 55
    assert by_job["101"]["MEMTEMP_C"] is None
    assert next(c["unit"] for c in doc["columns"] if c["name"] == "FB_USED_GB") == "GiB"
    _headers, _raw, doc = _csv_and_json(["100", "101", "--per-gpu", "--all-metrics"], capsys)
    assert [(row["fields"]["JOBID"], row["fields"]["GPU"], row["values"]["SM_ACT%"])
            for row in doc["rows"]] == [("100", "0", 50.0), ("100", "1", 80.0), ("101", "0", 20.0)]


@pytest.mark.parametrize("mode", [["--verify"], ["--ts", "1h", "--stats", "job"]])
def test_json_empty_series(monkeypatch, capsys, mode):
    _fake_ts(monkeypatch, "")
    cli.main(["100"] + mode + ["--json"])
    captured = capsys.readouterr()
    doc = json.loads(captured.out)
    assert list(doc) == (KEYS + ["verdict", "label", "withheld", "sources", "figures"]
                         if mode == ["--verify"] else KEYS)
    assert doc["rows"] == []
    assert doc["warnings"] == captured.err.splitlines()
    if mode == ["--verify"]:
        assert doc["verdict"] is None
        assert doc["label"] is None
        assert doc["withheld"] == ""
        assert doc["sources"] == []
        assert doc["columns"] == []
        assert doc["figures"] == []
        assert "no samples to verify" in doc["warnings"]
    else:
        assert "No samples to summarize." in doc["warnings"]


@pytest.mark.parametrize("mode", [["--verify"], ["--ts", "1h", "--stats", "gpu"]])
def test_json_series_collection_notes_go_to_stderr(monkeypatch, capsys, mode):
    _fake_ts(monkeypatch, _ts_rows(gpus=("0",)))
    emit = cli.emit_timeseries

    def noted(*args, **kwargs):
        print("collection note", end="")
        return emit(*args, **kwargs)

    monkeypatch.setattr(cli, "emit_timeseries", noted)
    cli.main(["100"] + mode + ["--json"])
    captured = capsys.readouterr()
    doc = json.loads(captured.out)
    assert captured.err == "collection note"
    assert doc["warnings"] == ["collection note"]
