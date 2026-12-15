import time

from sgpu.scope import policy, report
from sgpu.scope.job_eff import NO_DATA, JobRuntime
from sgpu.scope.report import RenderOptions

OPTIONS = RenderOptions(window=10800)


def _rows(uses, cpu="1.0", samples=200):
    end = int(time.time()) - 30
    return [{"JOBID": "100", "USER": "alice", "EPOCH": str(end - (samples - 1 - i) * 60),
             "NODE": "n1.cluster", "GPU": str(gpu), "MODEL": "NVIDIA H100",
             "GPU%": use, "CPU%": cpu}
            for gpu, use in enumerate(uses) for i in range(samples)], end


def _unit(uses, cpu="1.0", **kwargs):
    rows, _end = _rows(uses, cpu)
    return policy.classify_units(rows, ["GPU%", "CPU%"], OPTIONS, **kwargs).verdicts[0]


def _data(uses):
    rows, end = _rows(uses)
    return report.verify_figures(rows, ["GPU%", "CPU%"], OPTIONS, window_end=end + 30)


def test_each_card_of_a_unit_has_its_own_label():
    unit = _unit(["95.0", "0.0"])
    assert "wasteful" not in (unit.label, unit.gpu_label)
    assert unit.card_labels[("n1", "1")] == "wasteful"
    assert unit.card_labels[("n1", "0")] != "wasteful"


def test_the_label_of_a_lone_card_is_the_gpu_label():
    unit = _unit(["0.0"])
    assert unit.card_labels == {("n1", "0"): unit.gpu_label}


def test_a_withheld_unit_has_no_card_labels():
    young = _unit(["0.0"], runtimes={"100": JobRuntime(60, True)})
    lost = _unit(["0.0"], failed={"100": {"GPU%": "query failed"}})
    assert young.withheld and lost.withheld
    assert young.card_labels == {} and lost.card_labels == {}


def test_a_busy_cpu_does_not_vote_on_a_card():
    unit = _unit(["95.0", "0.0"], cpu="900.0")
    assert unit.card_labels[("n1", "1")] == "wasteful"


def test_job_verdict_over_every_card_is_the_verdict_of_today():
    data = _data(["95.0", "0.0"])
    assert (report.job_verdict(data) == report.job_verdict(data, units=None)
            == report.job_verdict(data, units={("n1", "0"), ("n1", "1")}))


def test_job_verdict_over_the_idle_card_is_wasteful():
    data = _data(["95.0", "0.0"])
    alone = report.job_verdict(data, units={("n1", "1")})
    whole = report.job_verdict(data)
    assert alone.gpu_name == "wasteful" and whole.gpu_name != "wasteful"
    assert alone.judged.get("CPU%") == whole.judged.get("CPU%")


def test_job_verdict_over_no_card_has_no_data():
    data = _data(["0.0"])
    assert report.job_verdict(data, units={("n9", "0")}).gpu_name == NO_DATA
