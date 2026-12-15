from sgpu.view import chart, tree

from .conftest import NONFINITE, gpu_percent_sample, gpu_percent_tree

UNSCALABLE = {"1": ["1.7e308", "-1.7e308"], "2": ["NaN", "inf"], "3": ["40", "60"]}


def test_a_card_charts_itself(sample):
    built = tree.build(*sample)
    gpu = built.users[1].jobs[0].hosts[0].gpus[0]

    data = chart.chart_data(gpu, "GPU%")
    assert data.shown == data.total == 1
    assert data.series[0].label == gpu.label
    assert sum(len(run) for run in data.series[0].runs) == 3


def test_a_node_overlays_its_cards_rather_than_averaging_them(sample):
    built = tree.build(*sample)
    host = built.users[1].jobs[0].hosts[0]

    data = chart.chart_data(host, "GPU%")
    assert [s.label for s in data.series] == ["GPU 0 H100", "GPU 1 H100"]
    highs = [max(y for run in s.runs for y in run.ys) for s in data.series]
    assert highs[0] > 80 and highs[1] < 20


def test_units_that_reported_nothing_for_this_metric_are_dropped(sample):
    built = tree.build(*sample)
    host = built.users[1].jobs[0].hosts[0]

    assert [label for label, _ in chart.leaf_units(host)] == ["GPU 0 H100", "GPU 1 H100", "host"]
    assert [s.label for s in chart.chart_data(host, "GPU%").series] == [
        "GPU 0 H100", "GPU 1 H100"]
    assert [s.label for s in chart.chart_data(host, "CPU%").series] == ["host"]


def test_a_gap_breaks_the_line_instead_of_spanning_it(sample):
    built = tree.build(*sample)
    gpu = built.users[1].jobs[0].hosts[0].gpus[0]

    series = chart.chart_data(gpu, "TENSOR%").series[0]
    assert len(series.runs) == 2
    assert [len(run) for run in series.runs] == [1, 1]
    assert sum(len(run) for run in series.runs) == 2


def test_a_continuous_series_is_a_single_run(sample):
    built = tree.build(*sample)
    gpu = built.users[1].jobs[0].hosts[0].gpus[0]
    assert len(chart.chart_data(gpu, "GPU%").series[0].runs) == 1


def test_x_is_minutes_since_a_shared_origin(sample):
    built = tree.build(*sample)
    host = built.users[1].jobs[0].hosts[0]

    data = chart.chart_data(host, "GPU%")
    starts = [s.runs[0].xs[0] for s in data.series]
    assert starts == [0.0, 0.0]
    assert data.series[0].runs[0].xs == (0.0, 0.5, 1.0)


def test_nothing_reported_is_an_empty_chart_that_says_so(sample):
    built = tree.build(*sample)
    mig = built.users[0].jobs[0].hosts[0].gpus[1]

    data = chart.chart_data(mig, "GPU%")
    assert data.is_empty
    assert data.shown == data.total == 0
    assert "nothing reported" in data.title


def test_a_single_sample_is_not_a_series(sample):
    built = tree.build(*sample)
    leaf = built.users[1].jobs[0].hosts[0].gpus[0].gpu_samples[0]
    assert chart.leaf_units(leaf) == []
    assert chart.chart_data(leaf, "GPU%").is_empty


def test_higher_levels_carry_enough_label_context(sample):
    built = tree.build(*sample)
    job = built.users[1].jobs[0]
    user = built.users[1]

    assert "holygpu7c26103:0" in [label for label, _ in chart.leaf_units(job)]
    assert any(label.startswith("36822372 ") for label, _ in chart.leaf_units(user))
    assert any(label.startswith("bala/") for label, _ in chart.leaf_units(built))


def test_the_overlay_is_capped_and_the_title_admits_it(sample):
    built = tree.build(*sample)

    data = chart.chart_data(built, "GPU%", cap=2)
    assert data.shown == 2
    assert data.total > 2
    assert data.capped
    assert "showing 2 of %d units" % data.total in data.title

    uncapped = chart.chart_data(built, "GPU%", cap=chart.CAP)
    assert not uncapped.capped
    assert uncapped.title == "GPU%"


def test_colors_cycle_and_are_stable(sample):
    built = tree.build(*sample)
    data = chart.chart_data(built, "GPU%")
    colors = [s.color for s in data.series]
    assert colors == [chart.PALETTE[i % len(chart.PALETTE)] for i in range(len(colors))]


def test_the_real_capture_charts_too(live_sample):
    built = tree.build(*live_sample)
    gpu = built.users[0].jobs[0].hosts[0].gpus[0]

    data = chart.chart_data(gpu, "DRAM%")
    assert data.series and sum(len(run) for run in data.series[0].runs) == 11
    assert len(data.series[0].runs) == 1


def test_a_percentage_always_gets_a_zero_to_hundred_axis():
    assert chart.y_limits("GPU%", [0.0] * 5) == (0.0, 100.0)
    assert chart.y_limits("GPU%", [42.5, 86.3]) == (0.0, 100.0)
    assert chart.y_limits("SM_ACT%", [99.0] * 11) == (0.0, 100.0)


def test_a_percentage_over_a_hundred_is_not_clipped():
    low, high = chart.y_limits("GMEM%", [0.0, 140.0])
    assert low == 0.0 and high > 140.0


def test_a_flat_non_percentage_gets_a_floor_of_zero():
    low, high = chart.y_limits("POWER_W", [111.0] * 5)
    assert low == 0.0 and high > 111.0


def test_a_varying_non_percentage_autoscales():
    assert chart.y_limits("POWER_W", [261.0, 283.0, 311.0]) is None


def test_no_values_means_no_forced_limits():
    assert chart.y_limits("GPU%", []) is None


def test_chart_data_carries_the_limits(sample):
    built = tree.build(*sample)
    gpu = built.users[1].jobs[0].hosts[0].gpus[0]

    assert chart.chart_data(gpu, "GPU%").ylim == (0.0, 100.0)
    assert chart.chart_data(gpu, "POWER_W").ylim is None
    assert chart.chart_data(gpu, "CPU%").ylim is None


def test_an_idle_card_is_visibly_on_the_floor(sample):
    columns = ["JOBID", "USER", "EPOCH", "TIME", "NODE", "GPU", "MODEL", "GPU%"]
    rows = [dict(zip(columns, ["1", "u", str(1700000000 + 60 * i), "", "n1", "0", "A100", "0.0"]))
            for i in range(5)]
    built = tree.build(columns, rows)
    gpu = built.users[0].jobs[0].hosts[0].gpus[0]

    data = chart.chart_data(gpu, "GPU%")
    assert data.ylim == (0.0, 100.0)
    assert all(y == 0.0 for run in data.series[0].runs for y in run.ys)


def test_nonfinite_readings_are_gaps_in_a_chart():
    built = gpu_percent_tree({"1": ["40", "NaN", "inf", "60", "-inf"], "2": list(NONFINITE)})

    data = chart.chart_data(built.users[0].jobs[0], "GPU%")
    assert [run.ys for run in data.series[0].runs] == [(40.0,), (60.0,)]
    assert data.ylim == (0.0, 100.0)
    assert chart.chart_data(built.users[0].jobs[1], "GPU%").is_empty


def test_a_unit_too_large_to_plot_is_left_out_and_named_in_the_title():
    data = chart.chart_data(gpu_percent_tree(UNSCALABLE), "GPU%")
    assert [line.label for line in data.series] == ["u/3 n1:0"]
    assert data.title == "GPU%  (1 left out: too large to plot)"
    assert data.ylim == (0.0, 100.0)


def test_a_chart_of_nothing_it_can_plot_is_empty_with_a_note():
    data = chart.chart_data(gpu_percent_tree({"1": ["1.7e308", "-1.7e308"],
                                              "2": ["NaN", "inf"]}), "GPU%")
    assert data.is_empty
    assert data.title == "GPU%: 1 left out, too large to plot"


def test_an_epoch_the_platform_cannot_show_puts_nothing_on_the_time_axis():
    columns, rows = gpu_percent_sample({"3": ["40", "60"]})
    rows.append(dict(rows[0], JOBID="4", EPOCH="1" + "0" * 400))
    data = chart.chart_data(tree.build(columns, rows), "GPU%")
    assert [line.label for line in data.series] == ["u/3 n1:0"]
    assert data.title == "GPU%"
