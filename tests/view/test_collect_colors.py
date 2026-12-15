import sys

from sgpu.view import collect

COLUMNS = ("JOBID", "USER", "EPOCH", "TIME", "NODE", "GPU", "MODEL", "GPU%", "SM_ACT%", "FOO")


def _fetch(jobid="7", foo="3"):
    rows = tuple(dict(zip(COLUMNS, (jobid, "alice", str(1_700_000_000 + 60 * i), "", "n1", "0",
                                    "A100", "50", "40", foo)))
                 for i in range(4))
    return collect.Fetch(columns=COLUMNS, rows=rows, fetched_at=0, selection="synthetic")


class _Broken:
    def grade(self, metric, value):
        raise ValueError("no band for %s" % metric)

    def for_tier(self, label):
        raise KeyError(label)

    def for_bucket(self, bucket):
        raise KeyError(bucket)


def test_a_metric_scope_has_no_thresholds_for_is_averaged_but_not_banded():
    verdicts = collect.classify(_fetch())
    assert verdicts.means["7"]["FOO"] == 3.0
    assert verdicts.band_for("7", "FOO") is None
    assert verdicts.band_for("7", "GPU%") in ("GOOD", "OK", "BAD")


def test_rows_without_a_job_id_are_not_classified():
    assert collect.classify(_fetch(jobid="")) is None


def test_classify_without_the_report_layer_returns_nothing(monkeypatch):
    monkeypatch.delattr("sgpu.scope.report")
    monkeypatch.setitem(sys.modules, "sgpu.scope.report", None)
    assert collect.classify(_fetch()) is None


def test_classify_with_a_config_that_cannot_load_returns_nothing(tmp_path):
    assert collect.classify(_fetch(), str(tmp_path / "absent.toml")) is None


def test_no_band_is_named_without_thresholds_or_when_grading_fails():
    assert collect._bucket_of(None, "GPU%", 50.0) == ""
    assert collect._bucket_of(_Broken(), "GPU%", 50.0) == ""


def test_a_palette_that_cannot_answer_leaves_everything_uncolored():
    def grade(metric, value, thresholds, palette):
        raise ValueError(metric)

    colors = collect.Colors(palette=_Broken(), thresholds=None, plot_palette=(1, 2),
                            grade=grade)
    assert colors.for_label("good") == ""
    assert colors.for_value("GPU%", 50.0) == ""
    assert colors.for_band("GOOD") == ""
    assert colors.chart_palette == (1, 2)


def test_a_band_that_is_not_one_of_the_three_has_no_color():
    from sgpu.scope import config
    colors = collect.colors()
    assert colors.for_band("MAYBE") == ""
    assert colors.for_band("GOOD") == config.load_config().palette.for_bucket("green")


def test_colors_without_the_plot_layer_are_none(monkeypatch):
    monkeypatch.delattr("sgpu.scope.plot")
    monkeypatch.setitem(sys.modules, "sgpu.scope.plot", None)
    assert collect.colors() is None


def test_colors_with_a_config_that_cannot_load_are_none(tmp_path):
    assert collect.colors(str(tmp_path / "absent.toml")) is None
