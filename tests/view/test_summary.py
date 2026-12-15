import pytest

from sgpu.view import collect, summary, tree

from .conftest import NONFINITE, gpu_percent_tree


def _verdicts(labels, bands=None, ranks=None, means=None):
    return collect.Verdicts(labels=labels, means=means or {}, bands=bands or {},
                            ranks=ranks or {}, voting=("GPU%",))


def test_the_group_is_taken_from_the_cursor(sample):
    built = tree.build(*sample)

    assert len(summary.jobs_under(built)) == 4
    assert [j.jobid for j in summary.jobs_under(built.users[0])] == ["36956205"]
    assert len(summary.jobs_under(built.users[1])) == 3

    job = built.users[1].jobs[0]
    assert summary.jobs_under(job) == [job]


def test_below_a_job_there_is_no_group_to_summarise(sample):
    built = tree.build(*sample)
    host = built.users[1].jobs[0].hosts[0]
    assert summary.jobs_under(host) == []
    assert summary.jobs_under(host.gpus[0]) == []

    lines = summary.summary_lines(host, built.metrics, None)
    assert "No jobs in this selection." in lines[0]


def test_bars_average_per_job_not_per_sample(sample):
    from sgpu.view import stats

    built = tree.build(*sample)
    rows = {bar.metric: bar for bar in summary.bars(built, built.metrics)}

    per_job = [float(stats.stats_for(job, "GPU%").mean)
               for job in summary.jobs_under(built)]
    assert rows["GPU%"].value == pytest.approx(sum(per_job) / len(per_job))

    all_samples = float(stats.stats_for(built, "GPU%").mean)
    assert rows["GPU%"].value != pytest.approx(all_samples)


def test_a_bar_only_counts_jobs_that_reported(sample):
    built = tree.build(*sample)
    rows = {bar.metric: bar for bar in summary.bars(built, built.metrics)}
    assert rows["CPU%"].jobs == 1
    assert rows["GPU%"].jobs == 4


def test_an_unmeasured_metric_is_a_dash_not_a_full_or_empty_bar(sample):
    columns = ["JOBID", "USER", "EPOCH", "TIME", "NODE", "GPU", "MODEL", "GPU%"]
    rows = [dict(zip(columns, ["1", "u", "1700000000", "", "n1", "0", "A100", "-"]))]
    built = tree.build(columns, rows)

    bar = summary.bars(built, ["GPU%"])[0]
    assert bar.value is tree.MISSING
    assert bar.filled == 0
    assert summary.bar_lines([bar])[0].split() == ["GPU%", "-"]


def test_a_job_whose_readings_are_all_nonfinite_has_no_bar_and_no_count():
    built = gpu_percent_tree({"1": list(NONFINITE)})

    bar = summary.bars(built, ["GPU%"])[0]
    assert (bar.value, bar.jobs, bar.filled) == (tree.MISSING, 0, 0)
    lines = summary.summary_lines(built, ["GPU%"], _verdicts({"1": "no-data"}))
    assert lines[2].split() == ["GPU%", "-"]
    assert [ln.split() for ln in lines if ln.startswith("GPU%")] == [
        ["GPU%", "-", "0", "0", "0", "0"]]


def test_nonfinite_readings_leave_the_mean_of_the_finite_ones():
    built = gpu_percent_tree({"1": ["NaN", "40", "inf", "60", "-inf"], "2": ["inf", "100"]})

    bar = summary.bars(built, ["GPU%"])[0]
    assert (bar.value, bar.jobs) == (75.0, 2)
    assert bar.filled == int(round(0.75 * summary.BAR_WIDTH))
    lines = summary.summary_lines(built, ["GPU%"], _verdicts({"1": "idle", "2": "busy"}))
    assert lines[2].split()[-1] == "75.0%"
    assert [ln.split() for ln in lines if ln.startswith("GPU%")] == [
        ["GPU%", "75", "2", "0", "0", "0"]]


@pytest.mark.parametrize("huge", ["1e308", "-1e308"])
def test_a_mean_that_overflows_renders_as_missing(huge):
    built = gpu_percent_tree({"1": [huge, huge]})

    bar = summary.bars(built, ["GPU%"])[0]
    assert (bar.jobs, bar.filled) == (1, 0)
    lines = summary.summary_lines(built, ["GPU%"], _verdicts({"1": "idle"}))
    assert lines[2].split() == ["GPU%", "-"]
    assert [ln.split() for ln in lines if ln.startswith("GPU%")] == [
        ["GPU%", "-", "1", "0", "0", "0"]]


def test_a_nonfinite_gauge_is_empty_and_shows_a_dash():
    for value in (float("inf"), float("-inf"), float("nan")):
        bar = summary.Bar(metric="GPU%", value=value, jobs=1, percent=True)
        assert bar.filled == 0
        assert summary.bar_lines([bar])[0].split() == ["GPU%", "-"]


def test_a_non_percentage_gets_a_number_and_no_gauge(sample):
    built = tree.build(*sample)
    line = [ln for ln in summary.bar_lines(summary.bars(built, ["POWER_W"]))][0]
    assert "POWER_W" in line
    assert "█" not in line and "░" not in line


def test_the_gauge_length_tracks_the_value():
    bar = summary.Bar(metric="GPU%", value=50.0, jobs=1, percent=True)
    assert bar.filled == summary.BAR_WIDTH // 2
    assert summary.Bar("GPU%", 0.0, 1, True).filled == 0
    assert summary.Bar("GPU%", 100.0, 1, True).filled == summary.BAR_WIDTH
    assert summary.Bar("GMEM%", 140.0, 1, True).filled == summary.BAR_WIDTH


def test_band_counts_sum_to_the_jobs_that_reported(sample):
    built = tree.build(*sample)
    jobids = [job.jobid for job in summary.jobs_under(built)]
    bands = {jobid: {"GPU%": band} for jobid, band in
             zip(jobids, ["GOOD", "BAD", "OK", "BAD"])}
    verdicts = _verdicts({j: "good" for j in jobids}, bands=bands)

    counts = {row.metric: row for row in
              summary.metric_counts(built, ["GPU%"], verdicts)}["GPU%"]
    assert counts.jobs == 4
    assert (counts.good, counts.ok, counts.bad) == (1, 1, 2)
    assert counts.good + counts.ok + counts.bad == counts.jobs


def test_the_counts_header_matches_jobscopes(sample):
    assert summary.HEADERS == ("METRIC", "USED", "JOBS", "GOOD", "OK", "BAD")


def test_without_verdicts_the_bars_still_work_and_say_what_is_missing(sample):
    built = tree.build(*sample)
    text = "\n".join(summary.summary_lines(built, built.metrics, None))
    assert "utilization (mean of 4 jobs)" in text
    assert "█" in text
    assert "needs sgpu scope" in text
    assert "USED" not in text and "JOBS" not in text
    assert "bimodal" not in text


def test_offenders_rank_worst_first(sample):
    built = tree.build(*sample)
    jobids = [job.jobid for job in summary.jobs_under(built)]
    verdicts = _verdicts(
        {jobids[0]: "good", jobids[1]: "wasteful",
         jobids[2]: "inefficient", jobids[3]: "average"},
        ranks={jobids[0]: 90.0, jobids[1]: 0.4, jobids[2]: 12.0, jobids[3]: 55.0})

    ranked = summary.offenders(built, verdicts)
    assert [row.rank for row in ranked] == [0.4, 12.0, 55.0, 90.0]
    assert ranked[0].label == "wasteful"


def test_offenders_are_capped_and_the_remainder_is_named(sample):
    built = tree.build(*sample)
    jobids = [job.jobid for job in summary.jobs_under(built)]
    verdicts = _verdicts({j: "good" for j in jobids},
                         ranks={j: float(i) for i, j in enumerate(jobids)})

    text = "\n".join(summary.summary_lines(built, built.metrics, verdicts, limit=2))
    assert "... 2 more jobs" in text


def test_the_bimodality_caveat_is_on_screen(sample):
    built = tree.build(*sample)
    jobids = [job.jobid for job in summary.jobs_under(built)]
    verdicts = _verdicts({j: "good" for j in jobids},
                         bands={j: {"GPU%": "GOOD"} for j in jobids})
    text = "\n".join(summary.summary_lines(built, built.metrics, verdicts))
    assert "bimodal" in text
    assert "GOOD/OK/BAD sum to JOBS" in text


def test_a_wide_pane_puts_the_ranked_jobs_beside_the_bars(sample):
    built = tree.build(*sample)
    jobids = [job.jobid for job in summary.jobs_under(built)]
    verdicts = _verdicts({j: "wasteful" for j in jobids},
                         bands={j: {"GPU%": "BAD"} for j in jobids},
                         ranks={j: float(i) for i, j in enumerate(jobids)})

    wide = summary.summary_lines(built, built.metrics, verdicts, width=120)
    narrow = summary.summary_lines(built, built.metrics, verdicts, width=60)

    assert any("utilization" in line and "worst first" in line for line in wide)
    assert not any("utilization" in line and "worst first" in line for line in narrow)
    for text in ("utilization", "worst first", "wasteful", "GOOD"):
        assert any(text in line for line in wide), text
        assert any(text in line for line in narrow), text
    assert len(wide) < len(narrow)


def test_an_unknown_width_stacks_rather_than_mangling(sample):
    built = tree.build(*sample)
    jobids = [job.jobid for job in summary.jobs_under(built)]
    verdicts = _verdicts({j: "good" for j in jobids}, ranks={j: 1.0 for j in jobids})
    assert summary.summary_lines(built, built.metrics, verdicts, width=0) == \
        summary.summary_lines(built, built.metrics, verdicts)


def test_side_by_side_pads_the_shorter_block():
    left = [[("aaa", "")], [("b", "")]]
    right = [[("1", "")], [("2", "")], [("3", "")]]

    assert summary.plain(summary.side_by_side(left, right, gap=2)) == [
        "aaa  1", "b    2", "     3"]
    assert summary.side_by_side(left[:1], []) == left[:1]
    assert summary.side_by_side([], right[:1]) == right[:1]


def test_padding_is_its_own_unstyled_span():
    left = [[("bar", "red")]]
    right = [[("label", "green")]]
    merged = summary.side_by_side(left, right, gap=2)[0]
    assert merged == [("bar", "red"), ("  ", ""), ("label", "green")]


def test_plain_drops_the_styles_and_keeps_the_layout(sample):
    built = tree.build(*sample)
    jobids = [job.jobid for job in summary.jobs_under(built)]
    verdicts = _verdicts({j: "wasteful" for j in jobids},
                         bands={j: {"GPU%": "BAD"} for j in jobids},
                         ranks={j: 1.0 for j in jobids})

    spans = summary.summary_spans(built, built.metrics, verdicts, None, width=120)
    assert summary.plain(spans) == summary.summary_lines(
        built, built.metrics, verdicts, width=120)


def test_colours_change_styles_and_never_the_text(sample):
    class FakeColors:
        def for_value(self, metric, value):
            return "red"

        def for_label(self, label):
            return "green"

        def for_band(self, band):
            return "yellow"

    built = tree.build(*sample)
    jobids = [job.jobid for job in summary.jobs_under(built)]
    verdicts = _verdicts({j: "wasteful" for j in jobids},
                         bands={j: {"GPU%": "BAD"} for j in jobids},
                         ranks={j: 1.0 for j in jobids})

    bare = summary.summary_spans(built, built.metrics, verdicts, None, width=120)
    painted = summary.summary_spans(built, built.metrics, verdicts, FakeColors(),
                                    width=120)

    assert summary.plain(bare) == summary.plain(painted)
    styles = {style for line in painted for _text, style in line if style}
    assert styles == {"red", "green", "yellow"}
