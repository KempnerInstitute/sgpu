from sgpu.view import stats, tree


def test_stats_reduce_only_the_samples_that_reported(sample):
    built = tree.build(*sample)
    gpu = built.users[1].jobs[0].hosts[0].gpus[0]

    gpu_pct = stats.stats_for(gpu, "GPU%")
    assert (gpu_pct.n, gpu_pct.minimum, gpu_pct.mean, gpu_pct.maximum) == (3, 88.0, 90.0, 92.0)

    tensor = stats.stats_for(gpu, "TENSOR%")
    assert tensor.n == 2
    assert tensor.mean == 17.5


def test_last_is_the_newest_reporting_sample_not_the_last_row(sample):
    built = tree.build(*sample)
    host = built.users[1].jobs[0].hosts[0]

    assert stats.stats_for(host.gpus[0], "GPU%").last == 88.0
    assert stats.stats_for(host.gpus[0], "TENSOR%").last == 17.0
    assert stats.stats_for(host.gpus[1], "GPU%").last == 14.0


def test_nothing_reported_is_missing_and_n_zero_never_zero_point_zero(sample):
    built = tree.build(*sample)
    mig = built.users[0].jobs[0].hosts[0].gpus[1]

    stat = stats.stats_for(mig, "GPU%")
    assert stat.n == 0
    for field in (stat.minimum, stat.mean, stat.maximum, stat.last):
        assert field is tree.MISSING
        assert field != 0.0
    assert stat is stats.NOTHING
    assert not stat.reported


def test_a_node_pools_its_cards(sample):
    built = tree.build(*sample)
    host = built.users[1].jobs[0].hosts[0]

    pooled = stats.stats_for(host, "GPU%")
    per_card = [stats.stats_for(gpu, "GPU%") for gpu in host.gpus]

    assert pooled.n == sum(card.n for card in per_card) == 5
    assert pooled.minimum == 12.0 and pooled.maximum == 92.0
    assert pooled.mean == (92 + 90 + 88 + 12 + 14) / 5


def test_a_job_pools_every_node(sample):
    built = tree.build(*sample)
    job = built.users[1].jobs[0]
    assert stats.stats_for(job, "GPU%").n == 6


def test_cgroup_metrics_live_on_the_node_not_the_cards(sample):
    built = tree.build(*sample)
    host = built.users[1].jobs[0].hosts[0]

    assert stats.stats_for(host.gpus[0], "CPU%").n == 0
    cpu = stats.stats_for(host, "CPU%")
    assert cpu.n == 2 and cpu.minimum == 42.0 and cpu.last == 44.0


def test_the_table_shows_every_metric_including_the_silent_ones(sample):
    built = tree.build(*sample)
    gpu = built.users[1].jobs[0].hosts[0].gpus[0]

    rows = stats.stats_table(gpu, built.metrics)
    assert [metric for metric, _stat in rows] == list(built.metrics)

    lines = stats.table_lines(gpu, built.metrics)
    assert lines[0].split() == ["METRIC", "MIN", "MEAN", "MAX", "LAST"]
    cpu_line = [ln for ln in lines if ln.startswith("CPU%")][0]
    assert cpu_line.split()[1:] == ["-", "-", "-", "-"]


def test_there_is_no_n_column_but_partial_coverage_is_still_named(sample):
    assert stats.HEADERS == ("METRIC", "MIN", "MEAN", "MAX", "LAST")

    built = tree.build(*sample)
    gpu = built.users[1].jobs[0].hosts[0].gpus[0]

    assert stats.coverage_note(gpu, built.metrics) == "partial: TENSOR% 2/3"
    assert stats.table_lines(gpu, built.metrics)[-1] == "partial: TENSOR% 2/3"


def test_a_complete_unit_gets_no_coverage_note(sample):
    built = tree.build(*sample)
    complete = built.users[1].jobs[1].hosts[0].gpus[0]
    assert stats.coverage_note(complete, built.metrics) == ""
    assert not stats.table_lines(complete, built.metrics)[-1].startswith("partial")


def test_a_metric_nothing_reported_is_not_called_partial(sample):
    built = tree.build(*sample)
    gpu = built.users[1].jobs[0].hosts[0].gpus[0]
    assert "CPU%" not in stats.coverage_note(gpu, built.metrics)


def test_points_keeps_gaps_that_stats_drops(sample):
    built = tree.build(*sample)
    gpu = built.users[1].jobs[0].hosts[0].gpus[0]

    pairs = stats.series(gpu, "TENSOR%")
    assert [value for _epoch, value in pairs] == [18.0, None, 17.0]
    assert [epoch for epoch, _v in pairs] == sorted(epoch for epoch, _v in pairs)
    assert stats.stats_for(gpu, "TENSOR%").n == 2


def test_a_sample_with_an_unparseable_epoch_is_still_counted():
    columns = ["JOBID", "USER", "EPOCH", "TIME", "NODE", "GPU", "MODEL", "GPU%"]
    rows = [dict(zip(columns, ["1", "u", "not-a-number", "", "n1", "0", "A100", "50.0"]))]
    built = tree.build(columns, rows)
    gpu = built.users[0].jobs[0].hosts[0].gpus[0]

    stat = stats.stats_for(gpu, "GPU%")
    assert stat.n == 1 and stat.mean == 50.0
    assert stats.series(gpu, "GPU%") == []
