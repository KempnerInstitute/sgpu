import pytest

from sgpu.scope import plot as jobscope_plot
from sgpu.view import spark, stats, tree

from .conftest import NONFINITE, gpu_percent_tree

CASES = [
    [],
    [None, None],
    [5.0],
    [5.0, 5.0, 5.0, 5.0],
    [1.0, 5.0, 2.0, 8.0, 3.0, 9.0, 4.0],
    [0.0, 100.0],
    [92.0, None, 88.0],
    [-3.0, 0.0, 7.5],
    [1e308, 0.0],
    [1e308, -1e308],
]


def test_nothing_plottable_gives_an_empty_result():
    for values in ([], [None], [None, None]):
        assert spark.braille_spark(values, 10) == ("", None, None)


def test_a_flat_series_does_not_divide_by_zero():
    line, lo, hi = spark.braille_spark([5.0] * 6, 8)
    assert lo == hi == 5.0
    assert len(line) == 8
    assert len(set(line)) == 1


def test_the_line_is_exactly_the_requested_width():
    for cells in (1, 4, 12, 40):
        line, _lo, _hi = spark.braille_spark([1.0, 2.0, 3.0], cells)
        assert len(line) == cells


def test_zero_or_negative_width_still_returns_something():
    for cells in (0, -5):
        line, _lo, _hi = spark.braille_spark([1.0, 2.0], cells)
        assert len(line) == 1


def test_every_glyph_is_in_the_braille_block():
    line, _lo, _hi = spark.braille_spark(CASES[4], 16)
    assert all(0x2800 <= ord(ch) <= 0x28FF for ch in line)


def test_none_is_dropped_not_treated_as_zero():
    with_hole, lo, hi = spark.braille_spark([92.0, None, 88.0], 8)
    without, lo2, hi2 = spark.braille_spark([92.0, 88.0], 8)
    assert (lo, hi) == (lo2, hi2) == (88.0, 92.0)
    assert with_hole == without


def test_spark_row_labels_and_ranges(sample):
    built = tree.build(*sample)
    gpu = built.users[1].jobs[0].hosts[0].gpus[0]

    row = spark.spark_row("GPU%", stats.spark_values(gpu, "GPU%"), 12)
    assert row.startswith("GPU%")
    assert "88.0-92.0" in row
    assert len(row.split()[1]) == 12


def test_spark_row_for_a_metric_nothing_reported_is_a_dash(sample):
    built = tree.build(*sample)
    mig = built.users[0].jobs[0].hosts[0].gpus[1]

    row = spark.spark_row("GPU%", stats.spark_values(mig, "GPU%"), 12)
    assert row.split() == ["GPU%", "-"]


def test_a_sparkline_of_only_nonfinite_readings_is_a_dash():
    gpu = gpu_percent_tree({"1": list(NONFINITE)}).users[0].jobs[0].hosts[0].gpus[0]

    values = stats.spark_values(gpu, "GPU%")
    assert values == [None, None, None]
    assert spark.spark_row("GPU%", values, 12).split() == ["GPU%", "-"]


def test_a_sparkline_drops_nonfinite_readings_as_it_drops_missing_ones():
    rows = []
    for cells in (["40", "NaN", "inf", "60", "-inf"], ["40", "-", "-", "60", "-"]):
        gpu = gpu_percent_tree({"1": cells}).users[0].jobs[0].hosts[0].gpus[0]
        rows.append(spark.spark_row("GPU%", stats.spark_values(gpu, "GPU%"), 12))
    assert rows[0] == rows[1]
    assert rows[0].endswith("40.0-60.0")


def test_a_span_that_overflows_renders_as_missing():
    assert spark.braille_spark([1e308, -1e308], 8) == ("", None, None)
    assert spark.braille_spark([1e308, 0.0, -1e308], 8) == ("", None, None)
    gpu = gpu_percent_tree({"1": ["1e308", "-1e308"]}).users[0].jobs[0].hosts[0].gpus[0]
    assert spark.spark_row("GPU%", stats.spark_values(gpu, "GPU%"), 12).split() == ["GPU%", "-"]


def test_a_nonfinite_value_is_dropped_like_a_missing_one():
    nan, inf = float("nan"), float("inf")
    assert (spark.braille_spark([inf, 1.0, nan, 2.0, -inf], 8)
            == spark.braille_spark([None, 1.0, None, 2.0, None], 8))
    assert spark.braille_spark([nan, inf, -inf], 8) == ("", None, None)


@pytest.mark.parametrize("values", CASES, ids=lambda v: str(len(v)) + "-values")
@pytest.mark.parametrize("cells", [1, 8, 20])
def test_spark_agrees_with_jobscopes_own(values, cells):
    assert spark.braille_spark(values, cells) == jobscope_plot.braille_spark(values, cells)


def test_parity_on_the_real_fixtures(sample, live_sample):
    for columns, rows in (sample, live_sample):
        built = tree.build(columns, rows)
        for user in built.users:
            for job in user.jobs:
                for host in job.hosts:
                    for gpu in host.gpus:
                        for metric in built.metrics:
                            values = stats.spark_values(gpu, metric)
                            assert (spark.braille_spark(values, 16)
                                    == jobscope_plot.braille_spark(values, 16)), (
                                "%s %s %s" % (gpu.label, metric, values))
