import json

import pytest

from sgpu.scope.errors import ScopeError
from sgpu.scope.slurm import JobRecord
from sgpu.sweep import allocation, kill_jobs, settings
from sgpu.sweep.scheduler import JobNow
from tests.digits import isdigit_spellings


@pytest.mark.parametrize("nodelist,details,per_node", [
    ("n[1-2]", ("gpu:h100:4(IDX:0-3)", "gpu:h100:2(IDX:0-1)"), {"n1": 4, "n2": 2}),
    ("n1", ("gpu:2(IDX:0,3)",), {"n1": 2}),
    ("n1", ("gpu(CNT:2)",), {"n1": 2}),
    ("n1", ("gpu:h100(CNT:3)",), {"n1": 3}),
    ("n1", ("gpu:h100:2(IDX:0-1),nvme:1(CNT:1)",), {"n1": 2}),
    ("n1", ("gpu:a100:1(IDX:0),gpu:h100:2(IDX:1-2)",), {"n1": 3}),
    ("n1,n2", ("gpu:h100:4(IDX:0-3)", ""), {"n1": 4, "n2": 0}),
    ("n1.cluster,n2.cluster", ("gpu:1(IDX:0)", "gpu:1(IDX:0)"), {"n1": 1, "n2": 1}),
], ids=["typed", "untyped", "count-only", "typed-count-only", "other-gres", "two-types",
        "node-without-gpus", "qualified-names"])
def test_gres_detail_gives_the_gpus_on_each_node(nodelist, details, per_node):
    assert allocation.placement(nodelist, details).per_node == per_node


@pytest.mark.parametrize("nodelist,details", [
    ("n1", ()),
    ("n[1-2]", ("gpu:h100:4(IDX:0-3)",)),
    ("n1", ("gpu:h100:2",)),
    ("n1", ("gpu:h100(IDX:0-1)",)),
    ("n1", ("gpu:h100:2(IDX:0-1)x",)),
    ("n1", ("gpu(CNT:two)",)),
    ("", ("gpu:h100:2(IDX:0-1)",)),
], ids=["no-detail", "fewer-than-nodes", "no-parentheses", "no-count", "trailing-text",
        "word-count", "no-nodes"])
def test_a_detail_that_cannot_be_read_gives_no_per_node_counts(nodelist, details):
    assert allocation.placement(nodelist, details).per_node is None


@pytest.mark.parametrize("nodelist,details,found", [
    ("n[1-2]", ("gpu:h100:4(IDX:0-3)", "gpu:h100:2(IDX:0-1)"), {"n1": {0, 1, 2, 3}, "n2": {0, 1}}),
    ("n1", ("gpu:2(IDX:0,3)",), {"n1": {0, 3}}),
    ("n1", ("gpu:h100:3(IDX:0-1,5)",), {"n1": {0, 1, 5}}),
    ("n1", ("gpu:h100:2(IDX:0-1),nvme:1(CNT:1)",), {"n1": {0, 1}}),
    ("n1", ("gpu:a100:1(IDX:0),gpu:h100:2(IDX:1-2)",), {"n1": {0, 1, 2}}),
    ("n1,n2", ("gpu:h100:4(IDX:0-3)", ""), {"n1": {0, 1, 2, 3}, "n2": set()}),
    ("n1.cluster", ("gpu:1(IDX:0)",), {"n1": {0}}),
], ids=["typed", "untyped", "ranges", "other-gres", "two-types", "node-without-gpus",
        "qualified-names"])
def test_gres_detail_gives_the_gpu_indices_on_each_node(nodelist, details, found):
    assert allocation.indices(nodelist, details) == found


@pytest.mark.parametrize("nodelist,details", [
    ("n1", ("gpu(CNT:2)",)),
    ("n1", ("gpu:h100:2(IDX:N/A)",)),
    ("n1", ("gpu:h100:2(IDX:0)",)),
    ("n1", ("gpu:h100(IDX:0-1)",)),
    ("n1", ("gpu:h100:2(IDX:1-0)",)),
    ("n1", ("gpu:a100:1(IDX:0),gpu:h100:1(IDX:0)",)),
    ("n[1-2]", ("gpu:1(IDX:0)",)),
    ("n1", ()),
    ("", ("gpu:1(IDX:0)",)),
], ids=["count-only", "not-applicable", "fewer-than-count", "no-count", "backward-range",
        "repeated", "fewer-than-nodes", "no-detail", "no-nodes"])
def test_a_detail_without_every_index_gives_no_indices(nodelist, details):
    assert allocation.indices(nodelist, details) is None


def test_the_warning_path_still_counts_gpus_it_cannot_index():
    assert allocation.indices("n1", ("gpu(CNT:2)",)) is None
    assert allocation.placement("n1", ("gpu(CNT:2)",)).per_node == {"n1": 2}


class _Series:
    def __init__(self, node, minor, uuid=None):
        self.key = ("7", node, minor, "GPU-%s-%s" % (node, minor) if uuid is None else uuid)


def _held(nodelist, *details):
    return JobNow(jobid="7", states=("RUNNING",), nodelist=nodelist, gres_detail=details)


@pytest.mark.parametrize("count", isdigit_spellings("2"), ids=ascii)
def test_a_gpu_count_in_digits_other_than_ascii_is_not_understood(count):
    assert allocation.placement("n1", ("gpu(CNT:%s)" % count,)).per_node is None
    assert allocation.placement("n1", ("gpu:h100:%s(IDX:0-1)" % count,)).per_node is None
    assert allocation.indices("n1", ("gpu:h100:%s(IDX:0-1)" % count,)) is None


@pytest.mark.parametrize("minor", isdigit_spellings("0"), ids=ascii)
def test_a_card_in_digits_other_than_ascii_is_not_a_minor_number(minor):
    reason = allocation.unmatched_indices("GPU%", [_Series("n1", minor)],
                                          _held("n1", "gpu:1(IDX:0)"))
    assert reason == "GPU%% names card n1:%s, which is not a minor number" % minor


def test_cards_on_a_node_whose_gres_list_is_out_of_minor_order_do_not_match():
    reason = allocation.unmatched_indices("GPU%", [_Series("n1", "1"), _Series("n1", "3")],
                                          _held("n1", "gpu:h100:2(IDX:0,2)"))
    assert "on n1 Slurm's GPU indices are 0,2 and the series come from minor numbers 1,3" in reason


def _counted(monkeypatch, **counts):
    """scontrol show node, faked: Slurm counts ``counts`` GPUs on each node. Returns the nodes
    asked about, one string for each call."""
    asked = []

    def run_capture(cmd, timeout, what, soft=False):
        assert cmd[:4] == ["scontrol", "-o", "show", "node"] and soft
        asked.append(cmd[4])
        return "".join("NodeName=%s CfgTRES=cpu=8,gres/gpu=%d\n" % one for one in counts.items())

    monkeypatch.setattr(allocation.slurm, "run_capture", run_capture)
    return asked


@pytest.mark.parametrize("nodelist,details,cards,ordered", [
    ("n1", ("gpu:h100:2(IDX:0,2)",), [("n1", "0"), ("n1", "2")], {"n1"}),
    ("n[1-2]", ("gpu:1(IDX:2)", "gpu:2(IDX:0-1)"), [("n1", "2"), ("n2", "0"), ("n2", "1")],
     {"n1", "n2"}),
    ("n1,n2", ("gpu:1(IDX:0)", ""), [("n1", "0")], {"n1"}),
], ids=["one-node", "two-nodes", "node-without-gpus"])
def test_cards_that_are_slurms_indices_on_verified_nodes_match(monkeypatch, nodelist, details,
                                                                cards, ordered):
    asked = _counted(monkeypatch)
    figures = [_Series(node, minor) for node, minor in cards]
    assert allocation.unmatched_indices("GPU%", figures, _held(nodelist, *details),
                                        frozenset(ordered), 5.0) == ""
    assert asked == []


def test_equal_indices_and_minors_on_a_node_not_verified_refuse_a_job_holding_part_of_it(
        monkeypatch):
    """Where indices 0-3 are minors 1,0,3,2, IDX 0,2 is minors 1,3: a join naming 0,2 is wrong."""
    asked = _counted(monkeypatch, n1=4)
    figures = [_Series("n1", "0"), _Series("n1", "2")]
    reason = allocation.unmatched_indices("GPU%", figures, _held("n1", "gpu:h100:2(IDX:0,2)"))
    assert reason == ("on n1 the job holds GPU indices 0,2 of the 4 GPUs Slurm counts there, "
                      "and the node is not in [kill] gres_in_minor_order, so an index may not "
                      "be the minor number of its card and the cards measured may be another "
                      "job's")
    assert asked == ["n1"]


def test_a_job_holding_every_gpu_of_a_node_not_verified_matches_whatever_its_order(monkeypatch):
    asked = _counted(monkeypatch, n1=4)
    figures = [_Series("n1", minor) for minor in ("1", "0", "3", "2")]
    assert allocation.unmatched_indices("GPU%", figures,
                                        _held("n1", "gpu:h100:4(IDX:0-3)")) == ""
    assert asked == ["n1"]


def test_a_verified_node_still_needs_the_indices_to_be_the_minors(monkeypatch):
    _counted(monkeypatch)
    reason = allocation.unmatched_indices("GPU%", [_Series("n1", "1"), _Series("n1", "3")],
                                          _held("n1", "gpu:h100:2(IDX:0,2)"), frozenset({"n1"}))
    assert "on n1 Slurm's GPU indices are 0,2 and the series come from minor numbers 1,3" in reason


@pytest.mark.parametrize("detail,counts,said", [
    ("gpu:1(IDX:1)", {"n1": 2}, "on n1 the job holds GPU indices 1 of the 2 GPUs Slurm counts"),
    ("gpu:2(IDX:0-1)", {"n1": 3}, "on n1 the job holds GPU indices 0,1 of the 3 GPUs Slurm"),
    ("gpu:2(IDX:0-1)", {"n2": 2}, "n1 is not in [kill] gres_in_minor_order, and scontrol show "
                                  "node gave no GPU count for it (gres/gpu in CfgTRES)"),
    ("gpu:2(IDX:0-1)", {}, "n1 is not in [kill] gres_in_minor_order, and scontrol show node "
                           "gave no GPU count"),
], ids=["one-of-two", "two-of-three", "count-of-another-node", "no-count"])
def test_a_node_not_verified_that_the_job_does_not_hold_whole_refuses(monkeypatch, detail,
                                                                      counts, said):
    asked = _counted(monkeypatch, **counts)
    cards = [_Series("n1", str(minor)) for minor in sorted(allocation.indices("n1", (detail,))["n1"])]
    reason = allocation.unmatched_indices("GPU%", cards, _held("n1", detail))
    assert said in reason
    assert asked == ["n1"]


def test_a_node_not_verified_that_the_job_holds_whole_matches_beside_a_verified_one(monkeypatch):
    _counted(monkeypatch, n2=2)
    cards = [_Series("n1", "3"), _Series("n2", "1"), _Series("n2", "0")]
    job = _held("n[1-2]", "gpu:1(IDX:3)", "gpu:2(IDX:0-1)")
    assert allocation.unmatched_indices("GPU%", cards, job, frozenset({"n1"}), 5.0) == ""


def test_slurms_gpu_count_of_each_node_is_gres_gpu_in_its_cfgtres(monkeypatch):
    calls = []

    def run_capture(cmd, timeout, what, soft=False):
        calls.append((cmd, timeout, soft))
        return ("NodeName=n1 Gres=gpu:h100:4(S:0-1) CfgTRES=cpu=64,mem=1000M,gres/gpu=4,"
                "gres/gpu:h100=4 AllocTRES=gres/gpu=2 Reason=see CfgTRES=gres/gpu=9\n"
                "NodeName=n2.cluster CfgTRES=cpu=64,mem=1000M AllocTRES=gres/gpu=1\n"
                "NodeName=n3.cluster CfgTRES=cpu=8,gres/gpu=8\n"
                "NodeName=n4.a CfgTRES=gres/gpu=2\nNodeName=n4.b CfgTRES=gres/gpu=4\n"
                "Node n5 not found\n")

    monkeypatch.setattr(allocation.slurm, "run_capture", run_capture)
    assert allocation.configured_gpus(["n1", "n2", "n3", "n4", "n5"], 5.0) == {"n1": 4, "n3": 8}
    assert calls == [(["scontrol", "-o", "show", "node", "n1,n2,n3,n4,n5"], 5.0, True)]


@pytest.mark.parametrize("answer", [None, ScopeError("command not found: scontrol")],
                         ids=["no-answer", "not-run"])
def test_scontrol_without_an_answer_counts_no_gpus(monkeypatch, answer):
    def run_capture(*args, **kwargs):
        if isinstance(answer, ScopeError):
            raise answer
        return answer

    monkeypatch.setattr(allocation.slurm, "run_capture", run_capture)
    assert allocation.configured_gpus(["n1"], 5.0) == {}


def _records(monkeypatch, out):
    """scontrol show node, faked: it prints ``out``, or raises it. Returns the nodes asked about."""
    asked = []

    def run_capture(cmd, timeout, what, soft=False):
        assert cmd[:4] == ["scontrol", "-o", "show", "node"] and soft
        asked.append(cmd[4])
        if isinstance(out, ScopeError):
            raise out
        return out

    monkeypatch.setattr(allocation.slurm, "run_capture", run_capture)
    return asked


@pytest.mark.parametrize("tres,kinds", [
    ("cpu=64,mem=1000M,gres/gpu=4,gres/gpu:h100=4", {"n1": "gpu"}),
    ("cpu=64,mem=1000M", {"n1": "cpu"}),
    ("cpu=64,gres/gpu=0", {"n1": "cpu"}),
    ("cpu=64,gres/gpu:a100=4", {"n1": "gpu"}),
    ("cpu=64,gres/gpu=x", {}),
    ("cpu", {}),
    ("", {}),
], ids=["gpu-node", "no-gres-gpu", "gres-gpu-zero", "typed-gres-only", "count-not-digits",
        "not-name-value", "empty"])
def test_a_node_is_gpu_kind_when_its_cfgtres_counts_a_gpu(monkeypatch, tres, kinds):
    _records(monkeypatch, "NodeName=n1.cluster CfgTRES=%s AllocTRES=gres/gpu=1\n" % tres)
    assert allocation.node_kinds(["n1"], 5.0) == kinds


@pytest.mark.parametrize("out", [None, "", "Node n2 not found\n",
                                 ScopeError("command not found: scontrol")],
                         ids=["no-answer", "no-record", "not-found", "not-run"])
def test_a_node_without_a_record_has_no_kind(monkeypatch, out):
    _records(monkeypatch, out)
    assert allocation.node_kinds(["n2"], 5.0) == {}


def test_node_kinds_asks_scontrol_once_for_every_host(monkeypatch):
    asked = _records(monkeypatch, "NodeName=n1 CfgTRES=gres/gpu=2\nNodeName=n2 CfgTRES=cpu=8\n")
    assert allocation.node_kinds(["n1", "n2", "n3"], 5.0) == {"n1": "gpu", "n2": "cpu"}
    assert asked == ["n1,n2,n3"]


def test_configured_gpus_and_node_kinds_read_the_same_records(monkeypatch):
    asked = _records(monkeypatch, "NodeName=n1 CfgTRES=cpu=8,gres/gpu=4\nNodeName=n2 CfgTRES=cpu=8\n"
                                  "NodeName=n3 CfgTRES=gres/gpu=0\n")
    assert allocation.configured_gpus(["n1", "n2", "n3"], 5.0) == {"n1": 4, "n3": 0}
    assert allocation.node_kinds(["n1", "n2", "n3"], 5.0) == {"n1": "gpu", "n2": "cpu", "n3": "cpu"}
    assert asked == ["n1,n2,n3", "n1,n2,n3"]


@pytest.mark.parametrize("gpus,hosts,kinds,found", [
    (2, ["n1"], {}, allocation.JobKind(problem="no node record for n1")),
    (0, ["n1", "n2"], {"n1": "cpu"}, allocation.JobKind(problem="no node record for n2")),
    (2, ["n1"], {"n1": "gpu"}, allocation.JobKind("gpu", ("n1",))),
    (2, ["n1", "n2"], {"n1": "cpu", "n2": "gpu"}, allocation.JobKind("gpu", ("n2",))),
    (0, ["n1"], {"n1": "cpu"}, allocation.JobKind("cpu")),
    (0, ["n1"], {"n1": "gpu"}, allocation.JobKind("cpu", ("n1",))),
    (0, ["n1", "n2"], {"n1": "gpu", "n2": "cpu"}, allocation.JobKind("cpu", ("n1",))),
], ids=["no-record", "no-record-of-second-node", "gpu-job", "gpu-job-on-two-kinds",
        "cpu-job", "cpu-job-on-gpu-node", "cpu-job-on-two-kinds"])
def test_a_jobs_kind_comes_from_its_gpus_and_its_nodes(gpus, hosts, kinds, found):
    assert allocation.job_kind(gpus, hosts, kinds) == found


@pytest.mark.parametrize("hosts,kinds", [
    (["n1"], {"n1": "cpu"}),
    (["n1", "n2"], {"n1": "cpu", "n2": "cpu"}),
], ids=["one-node", "two-nodes"])
def test_gpus_on_no_gpu_node_are_a_problem(hosts, kinds):
    found = allocation.job_kind(1, hosts, kinds)
    assert found.kind == "" and found.gpu_nodes == ()
    assert found.problem == ("Slurm allocated 1 GPU(s) to the job, and none of its nodes %s is a "
                             "GPU node (gres/gpu in CfgTRES)" % ", ".join(hosts))


def _kill_config(tmp_path, monkeypatch, text):
    path = tmp_path / "sweep.toml"
    path.write_text(text)
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(path))
    settings._CONFIG_CACHE.clear()


def test_gres_in_minor_order_names_every_node_of_its_hostlists(tmp_path, monkeypatch):
    _kill_config(tmp_path, monkeypatch,
                 '[kill]\ngres_in_minor_order = ["gpu[08-10,12]", " big.cluster "]\n')
    assert kill_jobs.kill_settings().minor_ordered == frozenset(
        {"gpu08", "gpu09", "gpu10", "gpu12", "big"})


def test_no_node_is_in_gres_in_minor_order_by_default():
    assert kill_jobs.kill_settings().minor_ordered == frozenset()


@pytest.mark.parametrize("value,said", [
    ('"gpu01"', "[kill] gres_in_minor_order must be a list"),
    ('["gpu[01-04"]', "[kill] gres_in_minor_order: 'gpu[01-04' is not a Slurm hostlist that "
                      "sgpu expands"),
    ('["gpu[1-2]a[3-4]"]', "'gpu[1-2]a[3-4]' is not a Slurm hostlist that sgpu expands"),
    ('["gpu[4-1]"]', "'gpu[4-1]' is not a Slurm hostlist"),
    ('["gpu 01"]', "'gpu 01' is not a Slurm hostlist"),
    ('["gpu01]"]', "'gpu01]' is not a Slurm hostlist"),
    ('[""]', "an empty name in gres_in_minor_order"),
    ('[1]', "gres_in_minor_order must list each entry as a quoted string"),
], ids=["bare-string", "open-bracket", "two-ranges", "backward-range", "space", "stray-bracket",
        "empty", "number"])
def test_a_gres_in_minor_order_that_is_not_hostlists_is_refused_when_loaded(tmp_path, monkeypatch,
                                                                            value, said):
    _kill_config(tmp_path, monkeypatch, "[kill]\ngres_in_minor_order = %s\n" % value)
    with pytest.raises(settings.ConfigError) as raised:
        kill_jobs.kill_settings()
    assert said in str(raised.value)


def test_a_partitions_gres_in_minor_order_is_checked_too(tmp_path, monkeypatch):
    _kill_config(tmp_path, monkeypatch, '[kill.gpu]\ngres_in_minor_order = ["gpu[01-04"]\n')
    with pytest.raises(settings.ConfigError, match=r"\[kill\.gpu\] gres_in_minor_order: "):
        settings.every_section(settings.config(), "kill", kill_jobs.KillSettings)


@pytest.mark.parametrize("job,figures,said", [
    (None, [_Series("n1", "0")], "does not describe the job"),
    (_held("n1", "gpu(CNT:1)"), [_Series("n1", "0")], "no list of GPU indices"),
    (_held("n1", "gpu:1(IDX:0)"), [_Series("n1", "x")], "not a minor number"),
    (_held("n1", "gpu:1(IDX:0)"), [_Series("n1", "0", uuid="")], "names no card UUID"),
    (_held("n1,n2", "gpu:1(IDX:0)", "gpu:1(IDX:0)"), [_Series("n1", "0")],
     "on n2 Slurm's GPU indices are 0 and the series come from minor numbers none"),
], ids=["not-listed", "count-only", "minor-not-a-number", "no-uuid", "node-unmeasured"])
def test_cards_that_cannot_be_matched_refuse(job, figures, said):
    assert said in allocation.unmatched_indices("GPU%", figures, job)


def test_types_and_sharing_are_read_from_every_node():
    found = allocation.placement("n[1-2]", ("gpu:nvidia_a100_1g.10gb:1(IDX:3)",
                                            "gpu:h100:1(IDX:0),shard:h100:2(2/4,0/4)"))
    assert found.types == ("h100", "nvidia_a100_1g.10gb")
    assert found.sharing == ("shard",)
    assert allocation.placement("n1", ("mps:a100:50(50/100)",)).sharing == ("mps",)


def _record():
    return JobRecord(jobid="7", state="RUNNING", name="train", runtime="", nodes="2", gpus=6,
                     stats={}, start=1_790_000_000, end=1_790_010_000, duration=10_000,
                     jobid_raw="7", cluster="", user="alice", nodelist="n[1-2]",
                     gpu_types=("h100",))


def _live(*details):
    return {"7": JobNow(jobid="7", states=("RUNNING",), nodelist="n[1-2]", gpus=6,
                        gres_detail=details)}


@pytest.mark.parametrize("live", [None, {}, {"7": JobNow(jobid="7")}],
                         ids=["squeue-failed", "not-listed", "no-detail"])
def test_a_job_squeue_does_not_describe_keeps_its_record(monkeypatch, live):
    monkeypatch.setattr(allocation, "live_jobs", lambda jobids, timeout: live)
    record = _record()
    assert allocation.with_placement({"7": record}, 5.0) == {"7": record}
    assert record.gpus_by_node is None


def test_squeue_adds_the_gpus_on_each_node_and_any_type_or_sharing(monkeypatch):
    asked = []

    def live_jobs(jobids, timeout):
        asked.append((list(jobids), timeout))
        return _live("gpu:h100:4(IDX:0-3)", "gpu:a100_mig:2(IDX:0-1),shard:a100:2(2/4,0/4)")

    monkeypatch.setattr(allocation, "live_jobs", live_jobs)
    found = allocation.with_placement({"7": _record()}, 5.0)["7"]
    assert asked == [(["7"], 5.0)]
    assert found.gpus_by_node == {"n1": 4, "n2": 2}
    assert found.gpu_types == ("a100_mig", "h100")
    assert found.gpu_sharing == ("shard",)


def test_live_jobs_asks_squeue_for_json_and_keeps_its_gres_detail(monkeypatch):
    calls = []

    class Proc:
        returncode, stderr = 0, ""
        stdout = json.dumps({"jobs": [{"job_id": 7, "job_state": ["RUNNING"],
                                       "nodes": "n[1-2]",
                                       "gres_detail": ["gpu:h100:4(IDX:0-3)",
                                                       "gpu:h100:2(IDX:0-1)"]}]})

    def run(argv, **kwargs):
        calls.append(argv)
        return Proc()

    monkeypatch.setattr(allocation.subprocess, "run", run)
    live = allocation.live_jobs(["7"], 5.0)
    assert calls == [["squeue", "--json", "--jobs=7"]]
    assert live["7"].gres_detail == ("gpu:h100:4(IDX:0-3)", "gpu:h100:2(IDX:0-1)")


def test_live_jobs_runs_squeue_through_whatever_subprocess_run_is_now():
    with pytest.raises(AssertionError, match="real squeue"):
        allocation.live_jobs(["7"], 5.0)
