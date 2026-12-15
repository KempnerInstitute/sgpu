from sgpu.view import tree

from .conftest import FIXTURES


def test_the_five_levels_nest_in_the_documented_order(sample):
    built = tree.build(*sample)

    assert [u.user for u in built.users] == ["alice", "bala"]

    bala = built.users[1]
    assert [j.jobid for j in bala.jobs] == ["36822372", "36822401_3", "36822401_10"]

    job = bala.jobs[0]
    assert [h.node for h in job.hosts] == ["holygpu7c26103", "holygpu7c26104"]
    assert [g.gpu for g in job.hosts[0].gpus] == ["0", "1"]
    assert job.hosts[0].gpus[0].sample_count == 3


def test_a_job_array_element_sorts_numerically_not_lexically(sample):
    bala = tree.build(*sample).users[1]
    assert [j.jobid for j in bala.jobs[1:]] == ["36822401_3", "36822401_10"]


def test_samples_are_ordered_by_epoch_even_when_the_csv_is_not(sample):
    gpu0 = tree.build(*sample).users[1].jobs[0].hosts[0].gpus[0]
    assert [s.epoch for s in gpu0.gpu_samples] == [1787163601, 1787163631, 1787163661]


def test_a_blank_gpu_column_is_a_host_row_not_a_gpu(sample):
    host = tree.build(*sample).users[1].jobs[0].hosts[0]
    assert [g.gpu for g in host.gpus] == ["0", "1"]
    assert len(host.host_samples) == 2
    assert host.host_samples[0].value("CPU%") == 42.0


def test_a_mig_instance_survives_as_a_string_and_sorts_beside_its_parent(sample):
    alice = tree.build(*sample).users[0]
    assert [g.gpu for g in alice.jobs[0].hosts[0].gpus] == ["0", "0.1"]
    assert isinstance(alice.jobs[0].hosts[0].gpus[1].gpu, str)


def test_an_absent_cell_is_missing_and_never_zero(sample):
    alice = tree.build(*sample).users[0]
    mig = alice.jobs[0].hosts[0].gpus[1]
    assert mig.gpu_samples[0].value("GPU%") is tree.MISSING

    a100 = alice.jobs[0].hosts[0].gpus[0]
    assert a100.gpu_samples[1].value("GPU%") is tree.MISSING


def test_a_mean_skips_missing_values_rather_than_counting_them_as_zero(sample):
    gpu0 = tree.build(*sample).users[1].jobs[0].hosts[0].gpus[0]
    assert gpu0.mean("GPU%") == 90.0

    assert gpu0.mean("TENSOR%") == 17.5


def test_a_mean_over_nothing_is_missing_not_zero(sample):
    mig = tree.build(*sample).users[0].jobs[0].hosts[0].gpus[1]
    assert mig.mean("GPU%") is tree.MISSING


def test_rollups_reach_every_level_so_no_pane_is_blank(sample):
    built = tree.build(*sample)
    bala, job = built.users[1], built.users[1].jobs[0]

    assert job.hosts[0].sample_count == 7
    assert job.sample_count == 8
    assert job.gpu_count == 3
    assert bala.sample_count == 10
    assert built.job_count == 4
    assert isinstance(built.users[0].mean("GMEM%"), float)


def test_metric_columns_are_whatever_is_not_an_identity_column(sample):
    built = tree.build(*sample)
    assert built.metrics == ("GPU%", "GMEM%", "SM_ACT%", "TENSOR%", "POWER_W", "CPU%", "MEM%")
    for name in tree.ID_COLUMNS:
        assert name not in built.metrics


def test_an_empty_selection_builds_an_empty_tree_rather_than_raising():
    built = tree.build([], [])
    assert built.is_empty
    assert built.job_count == 0
    assert built.sample_count == 0
    assert built.metrics == ()


def test_cell_value_handles_every_spelling_of_absent_that_jobscope_writes():
    assert tree.cell_value("") is tree.MISSING
    assert tree.cell_value("  ") is tree.MISSING
    assert tree.cell_value("-") is tree.MISSING
    assert tree.cell_value(None) is tree.MISSING
    assert tree.cell_value("nonsense") is tree.MISSING
    assert tree.cell_value("94.2") == 94.2
    assert tree.cell_value("94.2%") == 94.2
    assert tree.cell_value("0") == 0.0


def test_cell_value_treats_nan_and_infinities_as_missing():
    for raw in ("NaN", "nan", "inf", "-inf", "+Infinity", "NaN%", " -inf% "):
        assert tree.cell_value(raw) is tree.MISSING, raw


def test_format_value_never_prints_a_nonfinite_number():
    for value in (float("inf"), float("-inf"), float("nan")):
        assert tree.format_value(value) == "-"


def test_missing_is_falsy_but_is_not_zero():
    assert not tree.MISSING
    assert tree.MISSING != 0
    assert tree.MISSING != 0.0
    assert tree.MISSING != ""
    assert repr(tree.MISSING) == "MISSING"


def test_a_real_jobscope_capture_groups_the_same_way(live_sample):
    columns, rows = live_sample
    built = tree.build(columns, rows)

    assert built.job_count == 1
    assert built.sample_count == 11
    user = built.users[0]
    gpu = user.jobs[0].hosts[0].gpus[0]
    assert gpu.gpu == "0"
    assert "A100" in gpu.model
    assert gpu.sample_count == 11
    assert 0.0 <= gpu.mean("GPU%") <= 100.0


def test_the_real_capture_has_a_different_metric_set_and_that_is_fine(live_sample):
    columns, _rows = live_sample
    metrics = tree.metric_columns(columns)
    assert metrics == ("GPU%", "SM_ACT%", "TENSOR%", "DRAM%", "POWER_W", "CPU%", "MEM%")
    assert "GMEM%" not in metrics


def test_the_real_capture_begins_at_the_header_with_no_context_rows(live_sample):
    text = (FIXTURES / "live_onejob.csv").read_text()
    assert text.startswith("JOBID,")

    synthetic = (FIXTURES / "ts_sample.csv").read_text()
    assert not synthetic.startswith("JOBID,")
    assert tree.build(*live_sample).sample_count == 11
