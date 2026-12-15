from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from sgpu.scope import config as jconfig
from sgpu.scope.config import Thresholds
from sgpu.sweep import allocation, sweep

_COUNTERS = (
    "cpu_good_jobs", "cpu_bad_jobs", "cpu_small_jobs", "cpu_candidates",
    "cpu_qualified_jobs", "gpu_good_jobs", "gpu_bad_jobs", "good_jobs", "bad_jobs",
    "kind_refused_jobs",
)


@dataclass
class _Unit:
    jobid: str = "1"
    label: str = "no-data"
    gpu_label: str = "no-data"
    cpu_label: str = "wasteful"
    cards: bool = False
    means: dict[str, float] = field(default_factory=lambda: {"CPU%": 1.0})
    nodes: tuple[str, ...] = ("n1",)
    card_labels: dict[tuple[str, str], str] = field(default_factory=dict)

    @property
    def key(self) -> tuple[str]:
        return (self.jobid,)

    @property
    def found(self) -> dict[str, object]:
        return {"gpus": {"0"} if self.cards else set(), "nodes": self.nodes, "user": "alice"}


def _plan(cpu_jobs: bool = True, dry_run: bool = False) -> sweep.Plan:
    cfg = jconfig.Config(
        prometheus_url=None, sampling_period=60, sampling_period_explicit=False,
        site_prom_config_path=None, thresholds=Thresholds(),
        defaults=jconfig.Defaults(workers=8, timeout=60.0))
    return sweep.plan_for(
        sweep.Settings(partitions=("gpu",), window="180m", cpu_jobs=cpu_jobs, cpu_idle_count=4),
        SimpleNamespace(dry_run=dry_run, no_write=False), cfg)


def _job(jobid: str = "1", cpus: str = "8", gres: str = "N/A",
         node: str = "n1") -> dict[str, str]:
    return {"jobid": jobid, "cpus": cpus, "gres": gres, "node": node}


def _counts(split: sweep.KindRound, **expected: int) -> None:
    assert split.counts == {name: expected.get(name, 0) for name in _COUNTERS}


def _cpu_split(unit: _Unit, cpus: str = "8") -> sweep.KindRound:
    return sweep.split_by_kind(
        [unit], {unit.jobid: _job(unit.jobid, cpus)}, {unit.jobid: allocation.JobKind("cpu")}, _plan())


def test_missing_identity_refuses_even_a_carded_unit() -> None:
    unit = _Unit(cards=True, label="wasteful")
    split = sweep.split_by_kind([unit], {}, {"1": allocation.JobKind("gpu")}, _plan())
    _counts(split, kind_refused_jobs=1)
    assert split.refused == {"1"}
    assert split.carded == [unit]
    assert split.candidates == []


def test_problem_kind_is_refused_without_cards() -> None:
    split = sweep.split_by_kind(
        [_Unit()], {"1": _job()}, {"1": allocation.JobKind(problem="no node record for n1")}, _plan())
    _counts(split, kind_refused_jobs=1)
    assert split.refused == {"1"}
    assert split.carded == split.cpu_units == split.candidates == []


def test_gpu_kind_without_cards_is_dropped() -> None:
    split = sweep.split_by_kind(
        [_Unit(label="wasteful", gpu_label="wasteful")], {"1": _job(gres="gpu:1")},
        {"1": allocation.JobKind("gpu")}, _plan())
    _counts(split)
    assert split.carded == split.cpu_units == split.candidates == []
    assert split.refused == set()


def test_gpu_good_and_bad_counts_use_their_own_labels() -> None:
    units = [
        _Unit("1", label="good", gpu_label="inefficient", cards=True),
        _Unit("2", label="inefficient", gpu_label="good", cards=True),
        _Unit("3", label="wasteful", gpu_label="no-data", cards=True),
        _Unit("4", label="no-data", gpu_label="wasteful", cards=True),
    ]
    split = sweep.split_by_kind(
        units, {u.jobid: _job(u.jobid) for u in units},
        {u.jobid: allocation.JobKind("gpu") for u in units}, _plan())
    _counts(split, gpu_good_jobs=1, gpu_bad_jobs=1, good_jobs=1, bad_jobs=1)
    assert split.carded == units


@pytest.mark.parametrize("label", ["good", "excellent"])
def test_cpu_good_tiers_count_only_as_cpu_good(label: str) -> None:
    unit = _Unit(cpu_label=label, cards=True, label="inefficient", gpu_label="inefficient")
    split = _cpu_split(unit)
    _counts(split, cpu_good_jobs=1)
    assert split.cpu_units == [unit]
    assert split.carded == split.candidates == []


def test_cpu_inefficient_counts_only_as_cpu_bad() -> None:
    split = _cpu_split(_Unit(cpu_label="inefficient"))
    _counts(split, cpu_bad_jobs=1)
    assert split.candidates == []


def test_two_cpu_job_is_below_idle_cpu_count() -> None:
    split = _cpu_split(_Unit(), cpus="2")
    _counts(split, cpu_bad_jobs=1, cpu_small_jobs=1)
    assert split.candidates == []


def test_eight_cpu_job_at_one_percent_is_a_candidate() -> None:
    unit = _Unit()
    split = _cpu_split(unit)
    _counts(split, cpu_candidates=1)
    assert split.candidates == [unit]


def test_idle_cpu_count_equal_to_the_floor_is_a_candidate() -> None:
    unit = _Unit(means={"CPU%": 25.0})
    split = _cpu_split(unit)
    _counts(split, cpu_candidates=1)
    assert split.candidates == [unit]


@pytest.mark.parametrize("cpus", ["", "N/A", "0", "-1"])
def test_unreadable_or_nonpositive_cpu_count_is_not_a_candidate(cpus: str) -> None:
    split = _cpu_split(_Unit(), cpus=cpus)
    _counts(split)
    assert split.candidates == []


def test_missing_cpu_count_is_not_a_candidate() -> None:
    job = _job()
    del job["cpus"]
    split = sweep.split_by_kind(
        [_Unit()], {"1": job}, {"1": allocation.JobKind("cpu")}, _plan())
    _counts(split)
    assert split.candidates == []


def test_missing_cpu_mean_is_not_a_candidate() -> None:
    split = _cpu_split(_Unit(means={}))
    _counts(split)
    assert split.candidates == []


def test_cpu_no_data_is_not_counted_or_a_candidate() -> None:
    split = _cpu_split(_Unit(cpu_label="no-data"))
    _counts(split)
    assert split.candidates == []


def test_job_kinds_look_up_all_short_hosts_once(monkeypatch: pytest.MonkeyPatch) -> None:
    expanded = {"cpu-list": ["n2.example", "n1.example"], "gpu-list": ["n3.example"]}
    lookups: list[tuple[list[str], float | None]] = []
    calls: list[tuple[int, list[str]]] = []
    original = allocation.job_kind

    def nodes(hosts: list[str], timeout: float | None) -> dict[str, str]:
        lookups.append((hosts, timeout))
        return {"n1": "cpu", "n2": "cpu", "n3": "gpu"}

    def kind(gpus: int, hosts: list[str], kinds: dict[str, str]) -> allocation.JobKind:
        calls.append((gpus, hosts))
        return original(gpus, hosts, kinds)

    monkeypatch.setattr(sweep.slurm, "expand_nodelist", lambda text, timeout: expanded[text])
    monkeypatch.setattr(allocation, "node_kinds", nodes)
    monkeypatch.setattr(allocation, "job_kind", kind)
    monkeypatch.setattr(sweep, "_allocated_gpus", lambda *args: pytest.fail("No job needs a GPU count"))
    kinds, hosts = sweep.job_kinds_of(
        {"1": _job(node="cpu-list"), "2": _job("2", gres="gres/gpu:nvidia_h200:4", node="gpu-list")},
        12.0)
    assert lookups == [(["n1", "n2", "n3"], 12.0)]
    assert calls == [(0, ["n2", "n1"]), (4, ["n3"])]
    assert hosts == {"1": ["n2", "n1"], "2": ["n3"]}
    assert kinds == {"1": allocation.JobKind("cpu"), "2": allocation.JobKind("gpu", ("n3",))}


@pytest.mark.parametrize("gres,count", [
    ("N/A", 0), ("", 0), ("gres/gpu", 1), ("gres/gpu:unreadable", 1),
    ("gres/gpu:1", 1), ("gres/gpu:nvidia_h200:4", 4), ("gres/gpu:0", 0),
    ("gres/gpu:1,gres/mps:0", 1), ("gres/mps:0,gres/gpu:2", 2),
    ("gres/gpu:nvidia_h200:2,gres/gpu:nvidia_a100:1", 3), ("gpu:a100:2(S:0-1)", 2), ("gres/gpu=3", 3),
])
def test_job_kinds_read_gpu_count_from_gres(
    monkeypatch: pytest.MonkeyPatch, gres: str, count: int,
) -> None:
    calls: list[int] = []

    def kind(gpus: int, hosts: list[str], kinds: dict[str, str]) -> allocation.JobKind:
        calls.append(gpus)
        assert hosts == ["n1"]
        return allocation.JobKind("gpu" if gpus else "cpu", ("n1",))

    monkeypatch.setattr(sweep.slurm, "expand_nodelist", lambda *args: ["n1.example"])
    monkeypatch.setattr(allocation, "node_kinds", lambda *args: {"n1": "gpu"})
    monkeypatch.setattr(allocation, "job_kind", kind)
    monkeypatch.setattr(sweep, "_allocated_gpus", lambda *args: {"1": 0})
    sweep.job_kinds_of({"1": _job(gres=gres)}, 60.0)
    assert calls == [count]


def _on_gpu_node(monkeypatch: pytest.MonkeyPatch, allocated: object, kind: str = "gpu") -> None:
    monkeypatch.setattr(sweep.slurm, "expand_nodelist", lambda *args: ["n1.example"])
    monkeypatch.setattr(allocation, "node_kinds", lambda *args: {"n1": kind})
    monkeypatch.setattr(sweep, "_allocated_gpus", lambda *args: allocated)


@pytest.mark.parametrize("allocated,kind", [(2, "gpu"), (0, "cpu")])
def test_job_kinds_take_the_allocated_gpus_of_a_job_with_no_gpu_in_its_gres(
    monkeypatch: pytest.MonkeyPatch, allocated: int, kind: str,
) -> None:
    _on_gpu_node(monkeypatch, {"1": allocated})
    kinds, _ = sweep.job_kinds_of({"1": _job()}, 60.0)
    assert kinds["1"] == allocation.JobKind(kind, ("n1",))


def test_job_kinds_refuse_a_job_when_squeue_gives_no_gpu_count(monkeypatch: pytest.MonkeyPatch) -> None:
    _on_gpu_node(monkeypatch, None)
    monkeypatch.setattr(allocation, "job_kind", lambda *args: pytest.fail("The job must not be judged"))
    kinds, _ = sweep.job_kinds_of({"1": _job()}, 60.0)
    assert kinds["1"].kind == ""
    assert kinds["1"].problem == sweep.NO_GPU_COUNT


def test_job_kinds_refuse_a_job_that_slurm_no_longer_lists(monkeypatch: pytest.MonkeyPatch) -> None:
    _on_gpu_node(monkeypatch, {})
    kinds, _ = sweep.job_kinds_of({"1": _job()}, 60.0)
    assert kinds["1"].kind == ""
    assert kinds["1"].problem == sweep.NOT_LISTED


def test_job_kinds_refuse_a_listed_job_with_no_gpu_count(monkeypatch: pytest.MonkeyPatch) -> None:
    _on_gpu_node(monkeypatch, {"1": None})
    monkeypatch.setattr(allocation, "job_kind", lambda *args: pytest.fail("The job must not be judged"))
    kinds, _ = sweep.job_kinds_of({"1": _job()}, 60.0)
    assert kinds["1"].kind == ""
    assert kinds["1"].problem == sweep.NO_GPU_COUNT


def test_job_kinds_ask_once_for_all_unsure_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[tuple[list[str], float | None]] = []

    def allocated(jobids: list[str], timeout: float | None) -> dict[str, int]:
        asked.append((list(jobids), timeout))
        return {"1": 0, "3": 1}

    _on_gpu_node(monkeypatch, None)
    monkeypatch.setattr(sweep, "_allocated_gpus", allocated)
    kinds, _ = sweep.job_kinds_of(
        {"1": _job(), "2": _job("2", gres="gres/gpu:1"), "3": _job("3")}, 12.0)
    assert asked == [(["1", "3"], 12.0)]
    assert [kinds[jobid].kind for jobid in ("1", "2", "3")] == ["cpu", "gpu", "gpu"]


def test_job_kinds_ask_nothing_for_a_job_on_a_cpu_node(monkeypatch: pytest.MonkeyPatch) -> None:
    _on_gpu_node(monkeypatch, None, kind="cpu")
    monkeypatch.setattr(sweep, "_allocated_gpus", lambda *args: pytest.fail("No job needs a GPU count"))
    kinds, _ = sweep.job_kinds_of({"1": _job()}, 60.0)
    assert kinds["1"] == allocation.JobKind("cpu")


def test_job_kinds_ask_nothing_for_a_gpu_share(monkeypatch: pytest.MonkeyPatch) -> None:
    _on_gpu_node(monkeypatch, None)
    monkeypatch.setattr(sweep, "_allocated_gpus", lambda *args: pytest.fail("No job needs a GPU count"))
    kinds, _ = sweep.job_kinds_of({"1": _job(gres="gres/shard:4")}, 60.0)
    assert kinds["1"].kind == ""
    assert kinds["1"].problem == ("the GRES of the job names gres/shard and no GPU, so the job is not judged"
                                  " as a CPU job")


def test_allocated_gpus_reads_the_gpus_of_each_listed_job(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []
    job_now = sweep.scheduler.JobNow
    answer: list[dict[str, sweep.scheduler.JobNow] | None] = [
        {"1": job_now("1", gpus=2, cpus=8, gres_detail=("gpu:a100:2(IDX:0-1)",)),
         "3": job_now("3", cpus=4)}]

    class Fake:
        def __init__(self, timeout: float | None = None) -> None:
            seen.append(timeout)

        def jobs(self, jobids: list[str]) -> dict[str, sweep.scheduler.JobNow] | None:
            seen.append(list(jobids))
            return answer[0]

    monkeypatch.setattr(sweep.scheduler, "Scheduler", Fake)
    assert sweep._allocated_gpus(["1", "3"], 12.0) == {"1": 2, "3": 0}
    assert seen == [12.0, ["1", "3"]]
    answer[0] = None
    assert sweep._allocated_gpus(["1"], 12.0) is None


@pytest.mark.parametrize("fields,count", [
    ({}, None),
    ({"cpus": 4, "gres_detail": ("gpu:a100:1(IDX:0)",)}, None),
    ({"cpus": 4, "gres_detail": ("gpu:a100:4(IDX:0-1,4-5)", "")}, None),
    ({"cpus": 4, "gres_detail": ("shard:4",)}, None),
    ({"cpus": 4, "gres_detail": ("", "")}, 0),
    ({"cpus": 4}, 0),
    ({"gpus": 1}, 1),
    ({"cpus": 4, "gpus": 2, "gres_detail": ("gpu:a100:2(IDX:0-1)", "shard:1")}, 2),
])
def test_gpus_now_gives_no_count_that_the_answer_does_not_prove(fields: dict, count: int | None) -> None:
    assert sweep._gpus_now(sweep.scheduler.JobNow("1", **fields)) == count


@pytest.mark.parametrize("gres,names", [
    ("gres/shard:4", "gres/shard"), ("gres/mps:50", "gres/mps"), ("shard:2", "gres/shard"),
    ("gres/shard:1,gres/mps:10", "gres/shard, gres/mps"),
])
def test_job_kinds_refuse_a_gpu_share_with_no_gpu(
    monkeypatch: pytest.MonkeyPatch, gres: str, names: str,
) -> None:
    def kind(*args: object) -> allocation.JobKind:
        pytest.fail("A job with a GPU share and no GPU must not be judged by its hosts")

    monkeypatch.setattr(sweep.slurm, "expand_nodelist", lambda *args: ["n1.example"])
    monkeypatch.setattr(allocation, "node_kinds", lambda *args: {"n1": "gpu"})
    monkeypatch.setattr(allocation, "job_kind", kind)
    kinds, _ = sweep.job_kinds_of({"1": _job(gres=gres)}, 60.0)
    assert kinds["1"].kind == ""
    assert kinds["1"].problem == ("the GRES of the job names %s and no GPU, so the job is not judged"
                                  " as a CPU job" % names)


@pytest.mark.parametrize("health,count", [
    ({"qualified_jobs": 2, "cpu_qualified_jobs": 3}, 5),
    ({"qualified_jobs": 2}, 2),
    ({"qualified_jobs": 2, "cpu_qualified_jobs": None}, 2),
])
def test_confirmed_jobs_add_the_cpu_class(health: dict, count: int) -> None:
    assert sweep.confirmed_jobs(health) == count


def test_recorded_round_counts_confirmed_cpu_jobs(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    health = {"qualified_jobs": 0, "cpu_qualified_jobs": 1, "measured_jobs": 1, "slurm_jobs": 1,
              "classified_jobs": 1, "zero_power_units": 0, "power_units": 0, "identity_ok": True}
    monkeypatch.setattr(sweep, "measure_partition", lambda *args: (0, [{"jobid": "1"}], health))
    monkeypatch.setattr(sweep, "write_artifacts", lambda *args: ("x.jsonl",))
    monkeypatch.setattr(sweep, "write_health", lambda *args: None)
    plan = SimpleNamespace(no_write=False, out_dir="out", run_id="r1")
    assert sweep.sweep_one_partition("p", plan) == 0
    assert "1 qualified of 1" in capsys.readouterr().err


def test_empty_node_expansion_refuses_without_node_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(*args: object) -> dict[str, str]:
        pytest.fail("A round with no hosts must not look up node kinds")

    monkeypatch.setattr(sweep.slurm, "expand_nodelist", lambda *args: [])
    monkeypatch.setattr(allocation, "node_kinds", unexpected)
    kinds, hosts = sweep.job_kinds_of({"1": _job(node="missing")}, 60.0)
    assert hosts == {"1": []}
    assert kinds["1"].kind == ""
    assert kinds["1"].problem == "node list 'missing' expands to no host"


_HOST_KEYS = (
    "cpu_slurm_jobs", "cpu_measured_jobs", "cpu_nodes_with_jobs", "cpu_silent_nodes",
    "cpu_silent_node_count", "cpu_idle_count",
)
_NODES = {"n1": "cpu", "n2": "cpu", "n3": "cpu", "g1": "gpu"}
_Measured = tuple[int, list[dict] | None, dict | None]


@dataclass
class _Seen:
    swept: list[dict[str, object]] = field(default_factory=list)
    looked_up: list[list[str]] = field(default_factory=list)
    verified: list[tuple[object, ...]] = field(default_factory=list)


def _measure(monkeypatch: pytest.MonkeyPatch, units: list[_Unit],
             identity: dict[str, dict[str, str]], cpu_jobs: bool = True,
             identity_ok: bool = True, dry_run: bool = False,
             records: tuple[dict[str, bool], ...] = ()) -> tuple[_Measured, _Seen]:
    seen = _Seen()

    def swept(*args: object, **options: object) -> list[_Unit]:
        seen.swept.append(options)
        return list(units)

    def node_kinds(hosts: list[str], timeout: float | None) -> dict[str, str]:
        seen.looked_up.append(list(hosts))
        return {host: _NODES[host] for host in hosts if host in _NODES}

    def verify(*args: object) -> list[dict[str, bool]]:
        seen.verified.append(args)
        return list(records)

    monkeypatch.setattr(sweep, "identities_for", lambda *args: (identity, identity_ok))
    monkeypatch.setattr(sweep, "sweep_partition", swept)
    monkeypatch.setattr(sweep, "verify_all", verify)
    monkeypatch.setattr(allocation, "node_kinds", node_kinds)
    monkeypatch.setattr(sweep, "_allocated_gpus", lambda jobids, timeout: dict.fromkeys(jobids, 0))
    monkeypatch.setattr(sweep.slurm, "expand_nodelist",
                        lambda text, timeout: [host for host in str(text).split(",") if host])
    monkeypatch.setattr(sweep.disruption, "snapshot", lambda *args: {})
    monkeypatch.setattr(sweep.storage_health, "snapshot", lambda *args: {})
    monkeypatch.setattr(sweep.status_page, "snapshot", lambda *args: {})
    return sweep.measure_partition("gpu", _plan(cpu_jobs, dry_run)), seen


def _carded(jobid: str = "2", node: str = "g1") -> _Unit:
    return _Unit(jobid, label="wasteful", gpu_label="wasteful", cards=True, nodes=(node,))


def _mixed() -> tuple[list[_Unit], dict[str, dict[str, str]]]:
    units = [_Unit("1"), _carded(), _Unit("3", nodes=("g1",))]
    identity = {"1": _job("1"), "2": _job("2", gres="gres/gpu:1", node="g1"),
                "3": _job("3", gres="gres/gpu:1", node="g1")}
    return units, identity


def test_cpu_jobs_off_keeps_the_round_of_today(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    units, identity = _mixed()
    (status, records, health), seen = _measure(monkeypatch, units, identity, cpu_jobs=False)
    assert (status, records) == (0, [])
    assert seen.swept == [{}]
    assert seen.looked_up == []
    assert seen.verified == [([units[1]], "gpu", seen.verified[0][2], identity)]
    assert health is not None
    assert health["slurm_jobs"] == 3
    assert not set(health) & set(_COUNTERS + _HOST_KEYS)
    assert "cpu:" not in capsys.readouterr().err


def test_cpu_jobs_on_reads_host_units_and_looks_up_node_kinds_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    units, identity = _mixed()
    _, seen = _measure(monkeypatch, units, identity)
    assert seen.swept == [{"host_only": True}]
    assert seen.looked_up == [["g1", "n1"]]


def test_verify_all_gets_both_kinds_of_candidate_and_the_kinds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    units, identity = _mixed()
    _, seen = _measure(monkeypatch, units, identity)
    assert len(seen.verified) == 1
    candidates, partition, _, given, kinds = seen.verified[0]
    assert candidates == [units[1], units[0]]
    assert (partition, given) == ("gpu", identity)
    assert kinds == {"1": allocation.JobKind("cpu"), "2": allocation.JobKind("gpu", ("g1",)),
                     "3": allocation.JobKind("gpu", ("g1",))}


def test_snapshot_keeps_cpu_kind_jobs_out_of_the_counters_of_today(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    units, identity = _mixed()
    (_, _, health), _ = _measure(monkeypatch, units, identity)
    assert health is not None
    expected = {
        "slurm_jobs": 2, "classified_jobs": 1, "measured_jobs": 1, "no_data_jobs": 0,
        "wasteful_jobs": 1, "nodes_with_jobs": 1, "silent_nodes": [],
        "cpu_slurm_jobs": 1, "cpu_measured_jobs": 1, "cpu_nodes_with_jobs": 1,
        "cpu_silent_nodes": [], "cpu_silent_node_count": 0, "cpu_candidates": 1,
        "cpu_qualified_jobs": 0, "cpu_idle_count": 4, "kind_refused_jobs": 0,
    }
    assert {key: health[key] for key in expected} == expected


def test_snapshot_counts_the_cpu_confirmed_records(monkeypatch: pytest.MonkeyPatch) -> None:
    units, identity = _mixed()
    records = (
        {"qualified": False, "gpu_qualified": False, "cpu_qualified": True},
        {"qualified": True, "gpu_qualified": True, "cpu_qualified": False},
        {"qualified": False, "gpu_qualified": True},
    )
    (_, found, health), _ = _measure(monkeypatch, units, identity, records=records)
    assert found == list(records)
    assert health is not None
    assert [health[key] for key in ("cpu_qualified_jobs", "qualified_jobs",
                                    "gpu_qualified_jobs", "either_qualified_jobs")] == [1, 1, 2, 2]


def test_cpu_node_with_no_cpu_reading_is_silent(monkeypatch: pytest.MonkeyPatch) -> None:
    units = [_Unit("1", cpu_label="no-data", means={}), _Unit("2", nodes=("n3",))]
    identity = {"1": _job("1", node="n1,n2"), "2": _job("2", node="n3")}
    (_, _, health), _ = _measure(monkeypatch, units, identity)
    assert health is not None
    expected = {
        "cpu_slurm_jobs": 2, "cpu_measured_jobs": 1, "cpu_nodes_with_jobs": 3,
        "cpu_silent_nodes": ["n1", "n2"], "cpu_silent_node_count": 2,
        "slurm_jobs": 0, "nodes_with_jobs": 0, "silent_nodes": [],
    }
    assert {key: health[key] for key in expected} == expected


def test_failed_identity_lookup_gives_no_node_keys_and_no_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (_, _, health), seen = _measure(
        monkeypatch, [_carded(), _Unit("1")], {}, identity_ok=False)
    assert health is not None
    assert seen.looked_up == []
    assert seen.verified[0][0] == []
    expected = {"cpu_slurm_jobs": 0, "cpu_measured_jobs": 0, "kind_refused_jobs": 2,
                "classified_jobs": 1, "wasteful_jobs": 1}
    assert {key: health[key] for key in expected} == expected
    assert not {"cpu_nodes_with_jobs", "cpu_silent_nodes", "cpu_silent_node_count"} & set(health)


def test_carded_unit_of_a_refused_kind_stays_counted_and_is_no_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identity = {"2": _job("2", gres="gres/gpu:1", node="g9")}
    (_, _, health), seen = _measure(monkeypatch, [_carded(node="g9")], identity)
    assert health is not None
    assert seen.verified[0][0] == []
    assert seen.verified[0][4] == {"2": allocation.JobKind(problem="no node record for g9")}
    expected = {"slurm_jobs": 1, "classified_jobs": 1, "wasteful_jobs": 1,
                "kind_refused_jobs": 1, "cpu_slurm_jobs": 0}
    assert {key: health[key] for key in expected} == expected


def test_job_with_no_gpu_on_a_gpu_node_is_a_cpu_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unit = _Unit("1", nodes=("g1",))
    (_, _, health), seen = _measure(monkeypatch, [unit], {"1": _job("1", node="g1")})
    assert health is not None
    assert seen.verified[0][0] == [unit]
    assert seen.verified[0][4] == {"1": allocation.JobKind("cpu", ("g1",))}
    expected = {"slurm_jobs": 0, "cpu_slurm_jobs": 1, "cpu_candidates": 1,
                "cpu_nodes_with_jobs": 1}
    assert {key: health[key] for key in expected} == expected


def test_printed_line_has_the_cpu_part(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    identity = {"1": _job("1"), "2": _job("2", cpus="2")}
    _measure(monkeypatch, [_Unit("1"), _Unit("2"), _Unit("3")], identity)
    assert capsys.readouterr().err.splitlines() == [
        "sweep: gpu: 0 job(s), 0 wasteful, 0 gpu-wasteful only"
        "; cpu: 2 job(s), 2 wasteful, 1 below the idle CPU count, 1 kind refused"]


def test_dry_run_names_the_cpu_candidates(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    units, identity = _mixed()
    result, seen = _measure(monkeypatch, units, identity, dry_run=True)
    assert result == (0, None, None)
    assert seen.verified == []
    assert capsys.readouterr().err.splitlines()[1:] == ["  would verify 2", "  would verify 1"]


def test_unmeasured_health_has_the_cpu_keys_only_with_cpu_jobs() -> None:
    health = sweep.unmeasured_health("gpu", _plan(), {}, False, "prometheus is down")
    assert {name: health[name] for name in _COUNTERS} == dict.fromkeys(_COUNTERS, 0)
    assert health["cpu_idle_count"] == 4
    off = sweep.unmeasured_health("gpu", _plan(cpu_jobs=False), {}, False, "prometheus is down")
    assert not set(off) & set(_COUNTERS + _HOST_KEYS)
