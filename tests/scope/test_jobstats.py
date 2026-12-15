import base64
import gzip
import io
import math

import pytest

from sgpu.scope import cli, jobstats, models, nvml, plot, slurm
from sgpu.scope.jobstats import (
    GIB,
    MalformedSummary,
    bytes_to_gb,
    decode_admin_comment,
    gpu_model_from_tres,
    gpus_from_tres,
    jobstats_capacity,
    jobstats_detail,
    jobstats_metrics,
)
from tests.fake_sacct import answer, gpu_row

from .conftest import CPU_STATS, GPU_STATS, make_jobstats


def test_decode_round_trip():
    assert decode_admin_comment(make_jobstats(GPU_STATS)) == GPU_STATS


def test_decode_rejects_non_jobstats():
    assert decode_admin_comment("") == {}
    assert decode_admin_comment(None) == {}
    assert decode_admin_comment("JS1:Short") == {}
    assert decode_admin_comment("JS1:None") == {}
    assert decode_admin_comment("not a jobstats summary") == {}


def test_a_payload_that_does_not_decode_is_malformed():
    for comment in ("JS1:not-valid-base64!!", "JS1:", "JS1:" + base64.b64encode(b"x").decode()):
        with pytest.raises(MalformedSummary, match="^its payload does not decode$"):
            decode_admin_comment(comment)


def _payload(text: str) -> str:
    """JSON ``text``, written by hand, as jobstats stores a summary in AdminComment."""
    return "JS1:" + base64.b64encode(gzip.compress(text.encode())).decode()


@pytest.mark.parametrize("text, problem", [
    ("[]", "it is not a JSON object"),
    ('"nodes"', "it is not a JSON object"),
    ('{"nodes": []}', "nodes is not an object"),
    ('{"nodes": NaN}', "nodes is not an object"),
    ('{"nodes": {"n1": []}}', "a node is not an object"),
    ('{"nodes": {"n1": {"gpu_utilization": [90, 50]}}}',
     "a node's gpu_utilization is not an object"),
    ('{"nodes": {"n1": {"gpu_total_memory": Infinity}}}',
     "a node's gpu_total_memory is not an object"),
    ('{"nodes": {"n1": {"cpus": "4"}}}', "a node's cpus is not a number"),
    ('{"nodes": {"n1": {"cpus": null}}}', "a node's cpus is not a number"),
    ('{"nodes": {"n1": {"cpus": true}}}', "a node's cpus is not a number"),
    ('{"nodes": {"n1": {"used_memory": {"0": 1}}}}', "a node's used_memory is not a number"),
    ('{"nodes": {"n1": {"gpu_used_memory": {"0": "48G"}}}}',
     "a GPU's gpu_used_memory is not a number"),
    ('{"total_time": "01:00:00", "nodes": {}}', "total_time is not a number"),
    ('{"nodes": {"n1": {"total_memory": 1%s}}}' % ("0" * 30),
     "a node's total_memory is out of range"),
], ids=lambda value: value if len(value) < 40 else None)
def test_a_summary_not_in_the_shape_its_readers_take_is_malformed(text, problem):
    with pytest.raises(MalformedSummary) as exc:
        decode_admin_comment(_payload(text))
    assert str(exc.value) == problem


def test_keys_no_reader_takes_are_allowed():
    node = dict(GPU_STATS["nodes"]["node01"], cores=[0, 1], gpu_model={"0": "H100"})
    stats = dict(GPU_STATS, gpus=2, version="1", nodes={"node01": node})
    assert decode_admin_comment(make_jobstats(stats)) == stats


def test_nan_and_infinity_figures_in_the_json_are_unknown_not_malformed():
    stats = decode_admin_comment(_payload(
        '{"total_time": 100, "nodes": {"n1": {"cpus": NaN, "total_time": 50, '
        '"used_memory": Infinity, "total_memory": 16, "gpu_utilization": {"0": -Infinity}}}}'))
    got = jobstats_metrics(stats, gpus=1)
    assert got.state("CPU%") == got.state("MEM%") == got.state("GPU%") == models.UNKNOWN
    assert jobstats_capacity(stats) == (0, 16)


def test_a_capacity_with_an_unknown_node_is_unknown_not_partial():
    stats = {"nodes": {"n1": {"cpus": 4, "total_memory": 8}, "n2": {"cpus": math.inf}}}
    assert jobstats_capacity(stats) == (0, 8)


@pytest.mark.parametrize("runtime, cpus", [(100, 1e-307), (1e-200, 1e-200)])
def test_a_percentage_too_large_for_a_float_is_unknown_not_an_error(runtime, cpus):
    stats = {"total_time": runtime, "nodes": {"n1": {
        "cpus": cpus, "total_time": 50, "used_memory": 8 * GIB, "total_memory": 1e-300,
        "gpu_used_memory": {"0": 8 * GIB}, "gpu_total_memory": {"0": 1e-300}}}}
    got = jobstats_metrics(stats, gpus=1)
    assert got.state("CPU%") == got.state("MEM%") == got.state("GMEM%") == models.UNKNOWN
    assert "not a finite number" in got.by_header["CPU%"].reason
    assert len(jobstats_detail(stats)) == len(jobstats.jobstats_per_node(stats)) == 1


def test_a_malformed_summary_leaves_its_job_blank_and_the_rest_of_the_selection_renders(
        monkeypatch, capsys):
    summaries = {"101": make_jobstats(GPU_STATS), "102": make_jobstats({"nodes": []})}

    def sacct(cmd, timeout, what, soft=False):
        asked = cmd[cmd.index("-j") + 1].split(",")
        return answer(cmd, [gpu_row(jid, AdminComment=summaries[jid]) for jid in asked])

    monkeypatch.setattr(slurm, "run_capture", sacct)
    cli.main(["101", "102", "--no-dcgm", "--csv"])
    captured = capsys.readouterr()
    _header, parsed = plot.parse_csv(io.StringIO(captured.out))
    by_job = {row["JOBID"]: row for row in parsed}
    assert [by_job["101"][h] for h in ("CPU%", "MEM%", "GPU%", "GMEM%")] == ["75", "50", "70", "50"]
    assert [by_job["102"][h] for h in ("CPU%", "MEM%", "GPU%", "GMEM%")] == ["-"] * 4
    assert [line for line in captured.err.splitlines() if "summary" in line] == [
        "note: job 102: its jobstats summary is left out, because nodes is not an object"]
    assert "alice" not in captured.err


def test_gpus_from_tres():
    assert gpus_from_tres("billing=2,cpu=2,gres/gpu=4,mem=16G") == 4
    assert gpus_from_tres("cpu=2,mem=16G") == 0


@pytest.mark.parametrize("value", ["1.5", "4x", "4.0e0x", "1_6"])
def test_a_gpu_count_that_is_no_whole_number_is_not_truncated_to_one(value):
    assert gpus_from_tres("cpu=2,gres/gpu=%s,mem=16G" % value) == 0


def test_gpu_model_from_tres_reads_the_typed_gres():
    assert gpu_model_from_tres(
        "billing=2651,cpu=2,gres/gpu:nvidia_h100_80gb_hbm3=1,gres/gpu=1,mem=8G"
    ) == "nvidia_h100_80gb_hbm3"


def test_gpu_model_from_tres_is_empty_for_a_cpu_job():
    assert gpu_model_from_tres("cpu=8,mem=64G,node=1") == ""
    assert gpu_model_from_tres("") == ""
    assert gpu_model_from_tres(None) == ""


def test_gpu_model_from_tres_says_nothing_when_the_cards_disagree():
    assert gpu_model_from_tres(
        "cpu=4,gres/gpu:nvidia_h100_80gb_hbm3=1,gres/gpu:nvidia_h200=1,gres/gpu=2") == ""


def test_gpu_model_from_tres_ignores_the_untyped_entry():
    assert gpu_model_from_tres("cpu=2,gres/gpu=4,mem=16G") == ""
    assert gpus_from_tres("") == 0


def test_bytes_to_gb_trims_zeros():
    assert bytes_to_gb(8 * GIB) == "8GB"
    assert bytes_to_gb(0) == "0GB"
    assert bytes_to_gb(int(1.5 * GIB)) == "1.5GB"


def test_jobstats_metrics_gpu_job():
    got = jobstats_metrics(GPU_STATS, gpus=2)
    assert got.known() == {"CPU%": 75, "MEM%": 50, "GPU%": 70, "GMEM%": 50}


def test_jobstats_metrics_rounds_to_whole_percents_as_the_renderers_expect():
    got = jobstats_metrics(GPU_STATS, gpus=2)
    assert all(isinstance(v, int) for v in got.known().values())


def test_a_cpu_only_job_has_no_gpu_rather_than_an_unknown_one():
    got = jobstats_metrics(CPU_STATS, gpus=0)
    assert got.known() == {"CPU%": 50, "MEM%": 50}
    assert got.state("GPU%") == models.NA and got.state("GMEM%") == models.NA


def test_gpus_allocated_but_unsampled_is_unknown_not_na():
    got = jobstats_metrics(CPU_STATS, gpus=2)
    assert got.state("GPU%") == models.UNKNOWN
    assert "no GPU samples" in got.by_header["GPU%"].reason


def test_jobstats_metrics_empty():
    for stats in ({}, {"no_nodes": 1}):
        got = jobstats_metrics(stats)
        assert not got.by_header and got.known() == {}


def test_a_jobstats_summary_missing_its_core_count_is_unknown_not_zero():
    got = jobstats_metrics({"total_time": 100, "nodes": {"n1": {"total_time": 50}}})
    assert got.state("CPU%") == models.UNKNOWN
    assert got.value("CPU%") is None
    assert "core count" in got.by_header["CPU%"].reason


def test_a_jobstats_summary_missing_its_memory_allocation_is_unknown_not_zero():
    got = jobstats_metrics({"total_time": 100, "nodes": {"n1": {"cpus": 2, "total_time": 100}}})
    assert got.state("MEM%") == models.UNKNOWN
    assert got.value("MEM%") is None


def _as_tuple(row):
    return (row.node, row.unit) + tuple(row.cells[h] for h in jobstats.UNIT_HEADERS)


def test_jobstats_detail_gpu_job():
    rows = jobstats_detail(GPU_STATS)
    assert [_as_tuple(r) for r in rows] == [
        ("node01", "0", "75.0%", "8GB/16GB", "90%", "48GB/80GB", "60.0%"),
        ("node01", "1", "75.0%", "8GB/16GB", "50%", "32GB/80GB", "40.0%"),
    ]


def test_jobstats_detail_cpu_only():
    assert [_as_tuple(r) for r in jobstats_detail(CPU_STATS)] == [
        ("node02", "-", "50.0%", "4GB/8GB", "-", "-", "-"),
    ]


def test_a_unit_row_is_addressed_by_header_not_by_position():
    row = jobstats_detail(GPU_STATS)[0]
    assert row.node == "node01" and row.unit == "0"
    assert row.cells["GPU%"] == "90%"
    assert row.cells["CPU-MEM"] == "8GB/16GB"
    assert set(row.cells) == set(jobstats.UNIT_HEADERS)


NOT_FINITE = pytest.mark.parametrize("reading", [math.nan, math.inf, -math.inf],
                                     ids=["nan", "inf", "-inf"])


def _stored(**fields):
    """GPU_STATS with node01's ``fields`` replaced, as the summary decodes from Slurm."""
    node = dict(GPU_STATS["nodes"]["node01"], **fields)
    return decode_admin_comment(make_jobstats(dict(GPU_STATS, nodes={"node01": node})))


@NOT_FINITE
def test_a_stored_cpu_time_or_gpu_utilization_that_is_not_finite_is_unknown(reading):
    stats = _stored(total_time=reading, gpu_utilization={"0": reading, "1": 50})
    got = jobstats_metrics(stats, gpus=2)
    assert got.known() == {"MEM%": 50, "GMEM%": 50}
    assert got.state("CPU%") == got.state("GPU%") == models.UNKNOWN
    assert "not a finite number" in got.by_header["GPU%"].reason
    assert [_as_tuple(r) for r in jobstats_detail(stats)] == [
        ("node01", "0", "-", "8GB/16GB", "-", "48GB/80GB", "60.0%"),
        ("node01", "1", "-", "8GB/16GB", "50%", "32GB/80GB", "40.0%")]
    assert [_as_tuple(r) for r in jobstats.jobstats_per_node(stats)] == [
        ("node01", "2", "-", "8GB/16GB", "-", "80GB/160GB", "50.0%")]


@NOT_FINITE
def test_a_stored_memory_figure_that_is_not_finite_is_unknown(reading):
    stats = _stored(used_memory=reading, gpu_used_memory={"0": reading, "1": 32 * GIB})
    got = jobstats_metrics(stats, gpus=2)
    assert got.known() == {"CPU%": 75, "GPU%": 70}
    assert got.state("MEM%") == got.state("GMEM%") == models.UNKNOWN
    assert [_as_tuple(r) for r in jobstats_detail(stats)] == [
        ("node01", "0", "75.0%", "-", "90%", "-", "-"),
        ("node01", "1", "75.0%", "-", "50%", "32GB/80GB", "40.0%")]
    assert [_as_tuple(r) for r in jobstats.jobstats_per_node(stats)] == [
        ("node01", "2", "75.0%", "-", "70%", "-", "-")]


@NOT_FINITE
@pytest.mark.parametrize("field", ["cpus", "total_time", "gpu_utilization", "gpu_used_memory"])
def test_a_value_that_is_not_finite_is_stored_as_it_is_not_rounded(reading, field):
    assert jobstats.store_as(field, reading) is reading


@pytest.mark.parametrize("answer", ["NaN", "+Inf", "-Inf"])
def test_a_gpu_field_from_prometheus_that_is_not_finite_is_unknown_not_an_error(answer):
    class Client:
        def query(self, query, at, timeout=None):
            return [{"metric": {"host": "node01:9400", "minor_number": "0"},
                     "value": [at, answer]}]

    nodes = nvml.per_gpu_stats("100", 3600, 1000, Client())
    assert sorted(nodes["node01"]) == ["gpu_total_memory", "gpu_used_memory", "gpu_utilization"]
    stats = {"total_time": 3600, "nodes": nodes}
    got = jobstats_metrics(stats, gpus=1)
    assert got.state("GPU%") == got.state("GMEM%") == models.UNKNOWN
    assert [_as_tuple(r)[4:] for r in jobstats_detail(stats)] == [("-", "-", "-")]


def test_jobstats_detail_empty():
    assert jobstats_detail({}) == []


def test_a_capacity_without_its_usage_is_unmeasured_not_a_measured_zero():
    stats = {"total_time": 100, "nodes": {"n1": {"cpus": 2, "total_memory": 1024}}}
    got = jobstats_metrics(stats, gpus=0)
    assert got.state("CPU%") == got.state("MEM%") == models.UNKNOWN
    assert got.value("CPU%") is None and got.value("MEM%") is None
    assert "no CPU time for n1" in got.by_header["CPU%"].reason
    assert "no memory use for n1" in got.by_header["MEM%"].reason
    assert [_as_tuple(r) for r in jobstats.jobstats_per_node(stats)] == [
        ("n1", "0", "-", "-", "-", "-", "-")]
    assert [_as_tuple(r) for r in jobstats_detail(stats)] == [
        ("n1", "-", "-", "-", "-", "-", "-")]


def test_a_usage_stored_as_zero_is_a_measured_zero():
    stats = {"total_time": 100, "nodes": {"n1": {
        "cpus": 2, "total_time": 0, "used_memory": 0, "total_memory": 16 * GIB}}}
    assert jobstats_metrics(stats, gpus=0).known() == {"CPU%": 0, "MEM%": 0}
    assert [_as_tuple(r) for r in jobstats.jobstats_per_node(stats)] == [
        ("n1", "0", "0.0%", "0GB/16GB", "-", "-", "-")]


_WHOLE_NODE = {"cpus": 2, "total_time": 100, "used_memory": 8 * GIB, "total_memory": 16 * GIB}


@pytest.mark.parametrize("second, known, cells", [
    ({"cpus": 2, "total_memory": 16 * GIB}, {}, ("-", "-")),
    ({"used_memory": 8 * GIB, "total_memory": 16 * GIB}, {"MEM%": 50}, ("-", "8GB/16GB")),
    ({"cpus": 2, "total_time": 100}, {"CPU%": 50}, ("50.0%", "-")),
], ids=["capacity-only", "memory-only", "cpu-only"])
def test_a_node_without_one_half_of_a_figure_leaves_the_jobs_figure_unmeasured(
        second, known, cells):
    stats = {"total_time": 100, "nodes": {"n1": dict(_WHOLE_NODE), "n2": second}}
    assert jobstats_metrics(stats, gpus=0).known() == known
    assert [_as_tuple(r)[:4] for r in jobstats.jobstats_per_node(stats)] == [
        ("n1", "0", "50.0%", "8GB/16GB"), ("n2", "0") + cells]


def test_a_node_with_gpu_figures_alone_is_no_part_of_cpu_or_memory():
    from sgpu.scope.job_ave_stats import SLURM_NODE
    gpu_only = {k: v for k, v in GPU_STATS["nodes"]["node01"].items() if k.startswith("gpu_")}
    stats = {"total_time": 100, "nodes": {"node01": gpu_only, SLURM_NODE: {
        "cpus": 4, "total_time": 200, "used_memory": 4 * GIB, "total_memory": 16 * GIB}}}
    assert jobstats_metrics(stats, gpus=2).known() == {
        "CPU%": 50, "MEM%": 25, "GPU%": 70, "GMEM%": 50}
    assert [_as_tuple(r) for r in jobstats.jobstats_per_node(stats)] == [
        ("node01", "2", "-", "-", "70%", "80GB/160GB", "50.0%"),
        (SLURM_NODE, "0", "50.0%", "4GB/16GB", "-", "-", "-")]


def test_a_gpu_without_its_utilization_is_unmeasured_not_idle():
    stats = _stored(gpu_utilization={"0": 90})
    got = jobstats_metrics(stats, gpus=2)
    assert got.known() == {"CPU%": 75, "MEM%": 50, "GMEM%": 50}
    assert got.state("GPU%") == models.UNKNOWN
    assert "no GPU utilization for GPU 1 on node01" in got.by_header["GPU%"].reason
    assert [_as_tuple(r) for r in jobstats_detail(stats)] == [
        ("node01", "0", "75.0%", "8GB/16GB", "90%", "48GB/80GB", "60.0%"),
        ("node01", "1", "75.0%", "8GB/16GB", "-", "32GB/80GB", "40.0%")]
    assert [_as_tuple(r) for r in jobstats.jobstats_per_node(stats)] == [
        ("node01", "2", "75.0%", "8GB/16GB", "-", "80GB/160GB", "50.0%")]
    assert jobstats.gpu_count(stats) == 2


def test_a_gpu_without_its_memory_total_is_unmeasured_not_full():
    stats = _stored(gpu_total_memory={"0": 80 * GIB})
    got = jobstats_metrics(stats, gpus=2)
    assert got.known() == {"CPU%": 75, "MEM%": 50, "GPU%": 70}
    assert got.state("GMEM%") == models.UNKNOWN
    assert [_as_tuple(r)[4:] for r in jobstats_detail(stats)] == [
        ("90%", "48GB/80GB", "60.0%"), ("50%", "-", "-")]
    assert [_as_tuple(r)[4:] for r in jobstats.jobstats_per_node(stats)] == [
        ("70%", "-", "-")]


def test_the_scope_table_leaves_a_figure_blank_when_the_summary_lacks_its_usage(
        monkeypatch, capsys):
    node = {"cpus": 2, "total_memory": 16 * GIB, "gpu_utilization": {"0": 90},
            "gpu_used_memory": {"0": 48 * GIB, "1": 32 * GIB},
            "gpu_total_memory": {"0": 80 * GIB, "1": 80 * GIB}}
    summaries = {"101": make_jobstats(GPU_STATS),
                 "102": make_jobstats(dict(GPU_STATS, nodes={"node01": node}))}

    def sacct(cmd, timeout, what, soft=False):
        asked = cmd[cmd.index("-j") + 1].split(",")
        return answer(cmd, [gpu_row(jid, AdminComment=summaries[jid]) for jid in asked])

    monkeypatch.setattr(slurm, "run_capture", sacct)
    cli.main(["101", "102", "--no-dcgm", "--csv"])
    _header, parsed = plot.parse_csv(io.StringIO(capsys.readouterr().out))
    by_job = {row["JOBID"]: row for row in parsed}
    columns = ("CPU%", "MEM%", "GPU%", "GMEM%")
    assert [by_job["101"][h] for h in columns] == ["75", "50", "70", "50"]
    assert [by_job["102"][h] for h in columns] == ["-", "-", "-", "50"]
    cli.main(["102", "--no-dcgm", "--csv", "--per-gpu"])
    _header, cards = plot.parse_csv(io.StringIO(capsys.readouterr().out))
    assert [tuple(row[h] for h in ("GPU",) + jobstats.UNIT_HEADERS) for row in cards] == [
        ("0", "-", "-", "90%", "48GB/80GB", "60.0%"),
        ("1", "-", "-", "-", "32GB/80GB", "40.0%")]
