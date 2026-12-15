import math

from sgpu.store import collect as sc

START = 1_787_477_443
STEP = 60
END = START + 5 * STEP


class _Spec:
    def __init__(self, key, header):
        self.key, self.header = key, header


class _Rec:
    def __init__(self, nodes="1", cpus=16, mem_bytes=1024):
        self.jobid, self.jobid_raw = "41", 41
        self.start, self.end, self.duration = START, END, END - START
        self.state, self.partition, self.user = "COMPLETED", "kempner", "alice"
        self.account, self.gpu_model, self.gpus = "lab", "NVIDIA H200", 1
        self.nodes, self.cpus, self.mem_bytes = nodes, cpus, mem_bytes


def test_a_spec_without_both_a_header_and_a_key_maps_nothing():
    got = sc.header_keys([_Spec("smact", "SM_ACT%"), _Spec("", "GPU%"), _Spec("power", "")])
    assert got == {"SM_ACT%": "smact"}


def test_samples_off_the_runs_grid_or_outside_its_span_are_dropped():
    samples = {"GPU-a": {START - STEP: {"SM_ACT%": 1.0},
                         START + STEP // 2: {"SM_ACT%": 2.0},
                         START + STEP: {"SM_ACT%": 3.0},
                         END + STEP: {"SM_ACT%": 4.0}}}
    frags = sc.fragments_from_series(samples, "gpu", 41, START, START, STEP, END,
                                     {"SM_ACT%": "smact"})
    values = list(frags[0].values)
    assert len(values) == 6
    assert values[1] == 3.0
    assert sum(1 for v in values if not math.isnan(v)) == 1, values


def test_a_summary_header_scope_has_no_key_for_is_not_stored_at_any_level():
    keys = {"GPU%": "gpu"}
    figures = sc.figures_from_summary(
        overall={"GPU%": 50.0, "MYSTERY": 1.0},
        per_gpu={("n1", "0"): {"GPU%": 40.0, "MYSTERY": 2.0}},
        per_node={"n1": {"GPU%": 45.0, "MYSTERY": 3.0}},
        host={}, by_header=keys)
    assert sorted((f.level, f.unit, f.metric, f.value) for f in figures) == [
        ("gpu", "n1/0", "gpu", 40.0), ("job", "", "gpu", 50.0), ("node", "n1", "gpu", 45.0)]


def test_a_figure_that_is_not_a_number_is_kept_as_missing():
    figures = sc.figures_from_summary({"GPU%": "n/a"}, {}, {}, {"n1": {"cpus": "lots"}},
                                      {"GPU%": "gpu"})
    assert [(f.level, f.metric, f.value) for f in figures] == [("job", "gpu", None),
                                                               ("host", "cpus", None)]


def test_counts_sacct_could_not_express_become_zero_rather_than_failing():
    job = sc.job_of(_Rec(nodes="", cpus=None, mem_bytes="unknown"))
    assert (job.nodes, job.cpus_alloc, job.mem_alloc_bytes) == (0, 0, 0)
    assert sc.job_of(_Rec(nodes=" 2 ")).nodes == 2
