from dataclasses import replace

import pytest

from sgpu.scope import policy
from sgpu.scope.config import Thresholds
from sgpu.scope.job_eff import NO_DATA, SUPPRESSING, JobRuntime
from sgpu.scope.report import RenderOptions

from .test_card_verdict import OPTIONS, _rows, _unit


def _host_rows(cpu: str | None = "1.0", gpu: str | None = "") -> list[dict]:
    rows, _end = _rows(["0.0"], cpu=cpu)
    return [{**row, "GPU": gpu, "MODEL": "", "GPU%": None} for row in rows]


def _fetch(rows: list[dict], options: RenderOptions = OPTIONS,
           failed: dict[str, str] | None = None,
           runtimes: dict[str, JobRuntime] | None = None) -> policy.VerifyFetch:
    data = policy.verify_figures(rows, ["GPU%", "CPU%", "MEM%", "CPU_USER%"], options,
                                 failed=failed, runtimes=runtimes)
    assert data is not None
    return data


def test_cpu_only_unit_keeps_the_carrier_guard() -> None:
    unit = policy.classify_units(_host_rows(), ["GPU%", "CPU%"], OPTIONS).verdicts[0]
    assert unit.label == unit.gpu_label == NO_DATA
    assert unit.cpu_label == "wasteful"


@pytest.mark.parametrize(("cpu", "expected"), [("5", "inefficient"), ("60", "good")])
def test_cpu_only_unit_tiers(cpu: str, expected: str) -> None:
    unit = policy.classify_units(_host_rows(cpu), ["GPU%", "CPU%"], OPTIONS).verdicts[0]
    assert unit.cpu_label == expected


@pytest.mark.parametrize(("cpu", "label"), [("1", "wasteful"), ("60", "inefficient")])
def test_card_unit_keeps_its_votes_without_ceilinging_cpu(cpu: str, label: str) -> None:
    unit = _unit(["0.0"], cpu=cpu)
    assert unit.label == label
    assert unit.gpu_label == "wasteful"
    assert unit.card_labels == {("n1", "0"): "wasteful"}
    assert unit.cpu_label == ("wasteful" if cpu == "1" else "good")


@pytest.mark.parametrize("cpu", [None, "", "nan", "-1", "1001"])
def test_unit_without_valid_cpu_data(cpu: str | None) -> None:
    assert _unit(["0.0"], cpu=cpu).cpu_label == NO_DATA


def test_unit_cpu_uses_active_edges_even_when_not_voting() -> None:
    options = replace(OPTIONS, thresholds=Thresholds(
        by_metric={"CPU%": {"wasteful": 5}}, vote=("GPU%",)))
    rows, _end = _rows(["95.0"], cpu="3")
    unit = policy.classify_units(rows, ["GPU%", "CPU%"], options).verdicts[0]
    assert unit.label == unit.gpu_label == "good"
    assert unit.cpu_label == "wasteful"


def test_other_host_metrics_do_not_vote_on_unit_cpu() -> None:
    rows, _end = _rows(["0.0"])
    rows = [{**row, "MEM%": "95", "CPU_USER%": "95"} for row in rows]
    unit = policy.classify_units(
        rows, ["GPU%", "CPU%", "MEM%", "CPU_USER%"], OPTIONS).verdicts[0]
    assert unit.cpu_label == "wasteful"


def test_withheld_units_withhold_cpu() -> None:
    young = _unit(["0.0"], runtimes={"100": JobRuntime(60, True)})
    lost = _unit(["0.0"], failed={"100": {"GPU%": "query failed"}})
    unread = _unit(["nan"])
    for unit in (young, lost, unread):
        assert unit.withheld
        assert unit.cpu_label == NO_DATA


@pytest.mark.parametrize("level", ["job", "node", "gpu"])
def test_cpu_is_classified_at_every_unit_level(level: str) -> None:
    unit = _unit(["0.0"], cpu="60", level=level)
    assert unit.cpu_label == "good"


def test_failed_nonvoting_cpu_does_not_keep_a_unit_cpu_verdict() -> None:
    options = replace(OPTIONS, thresholds=Thresholds(vote=("GPU%",)))
    rows, _end = _rows(["95.0"], cpu="60")
    unit = policy.classify_units(
        rows, ["GPU%", "CPU%"], options,
        failed={"100": {"CPU%": "query failed"}}).verdicts[0]
    assert unit.label == unit.gpu_label == "good"
    assert unit.cpu_label == NO_DATA


@pytest.mark.parametrize("gpu", [None, "", " "])
def test_host_rows_pool_readings_without_cards(gpu: str | None) -> None:
    rows = _host_rows("60", gpu)
    rows[0]["MODEL"] = "NVIDIA H100"
    rows[0]["MEM%"] = "nan"
    unit = policy.classify_units(rows, ["GPU%", "CPU%", "MEM%"], OPTIONS).verdicts[0]
    assert unit.found["nodes"] == {"n1.cluster"}
    assert unit.found["values"] == {"CPU%": [60.0] * len(rows)}
    assert unit.found["seen"] == {"CPU%", "MEM%"}
    assert unit.found["gpus"] == set()
    assert unit.found["cards"] == unit.found["models"] == unit.card_labels == {}
    assert unit.label == unit.gpu_label == NO_DATA
    assert unit.cpu_label == "good"


def test_card_rows_keep_their_pooled_identity_and_labels() -> None:
    unit = _unit(["95.0", "0.0"])
    assert unit.found["gpus"] == {("n1.cluster", "0"), ("n1.cluster", "1")}
    assert unit.found["cards"] == {
        ("n1.cluster", "0"): {"GPU%": [19000.0, 200], "CPU%": [200.0, 200]},
        ("n1.cluster", "1"): {"GPU%": [0.0, 200], "CPU%": [200.0, 200]},
    }
    assert unit.found["models"] == {
        ("n1.cluster", "0"): "NVIDIA H100", ("n1.cluster", "1"): "NVIDIA H100"}
    assert unit.card_labels == {("n1", "0"): "good", ("n1", "1"): "wasteful"}


def test_missing_gpu_key_keeps_the_unknown_card() -> None:
    row = {"JOBID": "100", "NODE": "n1", "CPU%": "1", "MODEL": "NVIDIA H100"}
    found = policy.pool_samples([row], ["CPU%"], "job")[("100",)]
    assert found["gpus"] == {("n1", "?")}
    assert found["cards"] == {("n1", "?"): {"CPU%": [1.0, 1]}}
    assert found["models"] == {("n1", "?"): "NVIDIA H100"}


def test_host_rows_do_not_add_phantom_cards_to_a_mixed_unit() -> None:
    rows, _end = _rows(["95.0"])
    unit = policy.classify_units(
        rows + _host_rows("60"), ["GPU%", "CPU%"], OPTIONS).verdicts[0]
    assert unit.found["gpus"] == {("n1.cluster", "0")}
    assert set(unit.found["cards"]) == {("n1.cluster", "0")}
    assert unit.card_labels == {("n1", "0"): "good"}
    assert unit.means["CPU%"] == 30.5
    assert unit.cpu_label == "average"


def test_cpu_only_job_has_a_cpu_verdict() -> None:
    data = _fetch(_host_rows())
    verdict = policy.job_verdict(data)
    assert data.lead == "CPU%"
    assert verdict.name == "wasteful"
    assert verdict.gpu_name == NO_DATA
    assert verdict.cpu_name == "wasteful"


@pytest.mark.parametrize(("cpu", "expected"), [("5", "inefficient"), ("60", "good")])
def test_cpu_only_job_tiers(cpu: str, expected: str) -> None:
    verdict = policy.job_verdict(_fetch(_host_rows(cpu)))
    assert verdict.name == verdict.cpu_name == expected
    assert verdict.gpu_name == NO_DATA


@pytest.mark.parametrize(("cpu", "name"), [("1", "wasteful"), ("60", "inefficient")])
def test_card_job_keeps_its_votes_without_ceilinging_cpu(cpu: str, name: str) -> None:
    rows, _end = _rows(["0.0"], cpu=cpu)
    verdict = policy.job_verdict(_fetch(rows))
    assert verdict.name == name
    assert verdict.gpu_name == "wasteful"
    assert verdict.cpu_name == ("wasteful" if cpu == "1" else "good")


@pytest.mark.parametrize("cpu", [None, "", "nan", "-1", "1001"])
def test_job_without_valid_cpu_data(cpu: str | None) -> None:
    rows, _end = _rows(["0.0"], cpu=cpu)
    assert policy.job_verdict(_fetch(rows)).cpu_name == NO_DATA


def test_job_cpu_uses_active_edges_even_when_not_voting() -> None:
    options = replace(OPTIONS, thresholds=Thresholds(
        by_metric={"CPU%": {"wasteful": 5}}, vote=("GPU%",)))
    rows, _end = _rows(["95.0"], cpu="3")
    verdict = policy.job_verdict(_fetch(rows, options))
    assert verdict.name == verdict.gpu_name == "good"
    assert verdict.cpu_name == "wasteful"


def test_other_host_metrics_do_not_vote_on_job_cpu() -> None:
    rows, _end = _rows(["0.0"])
    rows = [{**row, "MEM%": "95", "CPU_USER%": "95"} for row in rows]
    assert policy.job_verdict(_fetch(rows)).cpu_name == "wasteful"


@pytest.mark.parametrize("host_only", [False, True])
@pytest.mark.parametrize("flag", SUPPRESSING)
def test_withheld_jobs_withhold_cpu(host_only: bool, flag: str) -> None:
    rows = _host_rows() if host_only else _rows(["0.0"])[0]
    data = _fetch(rows)
    data = replace(data, figures=[
        replace(f, flags=[flag]) if f.metric == data.lead else f for f in data.figures])
    verdict = policy.job_verdict(data)
    assert verdict.withheld == flag
    assert verdict.name == verdict.gpu_name == verdict.cpu_name == NO_DATA


@pytest.mark.parametrize("host_only", [False, True])
@pytest.mark.parametrize("flag", SUPPRESSING)
def test_flagged_cpu_withholds_cpu_when_cpu_does_not_vote(host_only: bool, flag: str) -> None:
    options = replace(OPTIONS, thresholds=Thresholds(vote=("GPU%",)))
    rows = _host_rows() if host_only else _rows(["0.0"])[0]
    data = _fetch(rows, options)
    data = replace(data, figures=[
        replace(f, flags=[flag]) if f.metric == "CPU%" else f for f in data.figures])
    verdict = policy.job_verdict(data)
    assert verdict.cpu_name == NO_DATA
    assert verdict.withheld == ""


@pytest.mark.parametrize("cpu_votes", [False, True])
def test_job_cpu_reads_the_busiest_node_even_when_not_voting(cpu_votes: bool) -> None:
    options = replace(OPTIONS, thresholds=Thresholds(
        vote=("GPU%", "CPU%") if cpu_votes else ("GPU%",)))
    rows, _end = _rows(["0.0"], cpu="1")
    busy = [{**row, "NODE": "n2.cluster", "CPU%": "60"} for row in rows]
    verdict = policy.job_verdict(_fetch(rows + busy, options))
    assert verdict.cpu_name == "good"
    assert verdict.name == ("inefficient" if cpu_votes else "wasteful")
    assert verdict.gpu_name == "wasteful"


def test_job_cpu_is_independent_of_selected_cards() -> None:
    rows, _end = _rows(["95.0", "0.0"], cpu="60")
    data = _fetch(rows)
    for units in (None, {("n1", "0")}, {("n1", "1")}, set()):
        assert policy.job_verdict(data, units=units).cpu_name == "good"


@pytest.mark.parametrize("cpu_votes", [False, True])
@pytest.mark.parametrize("reason", ["failed", "unread"])
def test_unknown_cpu_does_not_keep_a_job_cpu_verdict(cpu_votes: bool, reason: str) -> None:
    options = replace(OPTIONS, thresholds=Thresholds(
        vote=("GPU%", "CPU%") if cpu_votes else ("GPU%",)))
    rows, _end = _rows(["95.0"], cpu="60")
    data = _fetch(rows, options)
    data = replace(data, **{reason: {"CPU%": "CPU% is unknown"}})
    verdict = policy.job_verdict(data)
    assert verdict.cpu_name == NO_DATA
    assert verdict.gpu_name == "good"
    assert verdict.name == (NO_DATA if cpu_votes else "good")
