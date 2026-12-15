import pytest

from sgpu.scope import job_eff
from sgpu.scope.config import TIER_NAMES, Thresholds

STEP = 60


def test_grade_of_keeps_the_verdict_ballot_and_floor_readings():
    bands = Thresholds()
    cards = {"GPU%": 90.0, "SM_ACT%": 90.0}
    values = {**cards, "POWER_W": 1.0}
    got = job_eff.grade_of(values, "", bands)
    assert got is not None
    assert got.ballot == cards
    assert got.floor_readings == {h: values.get(h) for h in bands.floors}
    assert got.verdict == job_eff.classify(
        cards, bands, {"POWER_W": 1.0}, columns=list(cards)) == "inefficient"


@pytest.mark.parametrize("values", [{}, {"POWER_W": 1.0}])
def test_grade_of_has_no_grade_without_a_voting_header(values):
    assert job_eff.grade_of(values, "", Thresholds()) is None


def pairs(values, step=STEP, start=1_000_000):
    return [(start + i * step, v) for i, v in enumerate(values) if v is not None]


def test_bucket_edges_tile_the_span_with_no_hole_and_no_overlap():
    edges = job_eff.bucket_edges(0, 100, 4)
    assert len(edges) == 4
    assert edges[0][0] == 0 and edges[-1][1] == 100
    for (_lo, hi), (next_lo, _next_hi) in zip(edges, edges[1:]):
        assert hi == next_lo


def test_a_bucket_nothing_was_measured_in_is_none_not_zero():
    got = job_eff.bucket(pairs([5] * 10), 1_000_000, 1_000_000 + 1200, 4)
    assert got[0] == 5 and got[1] == 5
    assert got[2] is None and got[3] is None
    zeros = job_eff.bucket(pairs([0] * 20), 1_000_000, 1_000_000 + 1200, 4)
    assert all(v == 0 for v in zeros)


def test_bucket_returns_one_value_per_bucket_whatever_the_sample_count():
    for n in (1, 3, 40, 200):
        assert len(job_eff.bucket(pairs([5] * 20), 1_000_000, 1_000_000 + 1200, n)) == n


def test_the_last_bucket_includes_the_closing_stamp():
    start, end = 1_000_000, 1_000_060
    assert job_eff.bucket([(end, 9.0)], start, end, 2)[-1] == 9.0


def test_bucket_takes_a_reducer_so_a_peak_survives_a_coarse_cell():
    stamped = pairs([0, 100, 0, 100])
    start, end = 1_000_000, 1_000_180
    assert job_eff.bucket(stamped, start, end, 1) == [50.0]
    assert job_eff.bucket(stamped, start, end, 1, reduce=max) == [100.0]


def test_full_scale_is_fixed_rather_than_the_data_s_own_range():
    t = Thresholds()
    assert job_eff.full_scale(t, "GPU%") == 100.0
    assert job_eff.full_scale(t, "CPU%") == 100.0
    assert job_eff.full_scale(t, "POWER_W") == 2 * t.floor_of("POWER_W")
    assert job_eff.full_scale(t, "MEM%") is None
    assert job_eff.full_scale(t, "TEMP_C") is None


def test_cpu_shares_the_default_wasteful_edge():
    t = Thresholds()
    assert t.tier("CPU%", 3) == "inefficient"
    assert t.tier("CPU%", 1.9) == "wasteful"


def test_a_cpu_edge_of_5_from_the_config_marks_3_wasteful():
    t = Thresholds(by_metric={"CPU%": {"wasteful": 5.0}})
    assert t.tier("CPU%", 3) == "wasteful"


def test_idle_and_active_sum_to_what_was_measured_not_to_the_window():
    stamped = pairs(([1] * 30) + ([90] * 70))
    got = job_eff.measured_time(stamped, 2.0, STEP, expected=150)
    assert got.idle == 30 * STEP
    assert got.active == 70 * STEP
    assert got.missing == 50 * STEP
    assert got.idle + got.active == 100 * STEP != 150 * STEP


def test_missing_is_zero_without_something_to_compare_against():
    assert job_eff.measured_time(pairs([1] * 10), 2.0, STEP).missing == 0


def test_measured_time_has_no_answer_without_a_cutoff():
    assert job_eff.measured_time(pairs([1] * 10), None, STEP) is None
    assert job_eff.measured_time([], 2.0, STEP) is None


def test_gpus_idle_at_different_times_were_never_idle_together():
    first = job_eff.idle_stamps(pairs(([1] * 50) + ([90] * 50)), 2.0)
    second = job_eff.idle_stamps(pairs(([90] * 50) + ([1] * 50)), 2.0)
    assert job_eff.concurrent_idle([first, second], STEP) == 0


def test_concurrent_idle_is_the_instants_they_shared():
    both = job_eff.idle_stamps(pairs(([90] * 40) + ([1] * 60)), 2.0)
    one = job_eff.idle_stamps(pairs(([90] * 70) + ([1] * 30)), 2.0)
    assert job_eff.concurrent_idle([both, one], STEP) == 30 * STEP


def test_a_unit_with_no_sample_at_an_instant_is_not_assumed_idle_through_it():
    idle = job_eff.idle_stamps(pairs([1] * 100), 2.0)
    patchy = job_eff.idle_stamps(pairs([1, None] * 50), 2.0)
    assert job_eff.concurrent_idle([idle, patchy], STEP) == 50 * STEP


def test_sustain_is_five_minutes_however_coarse_the_scrape():
    assert job_eff.sustain_samples(60) == 5
    assert job_eff.sustain_samples(30) == 10
    assert job_eff.sustain_samples(600) == 3


def test_a_job_that_stopped_an_hour_ago_names_when():
    stamped = pairs(([90] * 150) + ([1] * 60))
    got = job_eff.went_idle(stamped, 2.0, STEP)
    assert got.seconds == 60 * STEP
    assert got.at == stamped[150][0]


def test_one_dip_between_batches_is_not_a_transition():
    assert job_eff.went_idle(pairs(([90] * 100) + ([1] * 3)), 2.0, STEP) is None


def test_a_job_still_working_has_not_gone_idle():
    assert job_eff.went_idle(pairs(([1] * 60) + ([90] * 150)), 2.0, STEP) is None


def test_a_series_that_never_ran_reports_no_transition():
    assert job_eff.went_idle(pairs([1] * 200), 2.0, STEP) is None


def test_a_bursty_job_that_flatlined_still_reports_when_it_stopped():
    got = job_eff.went_idle(pairs(([100, 0] * 60) + ([0.2] * 120)), 2.0, STEP)
    assert got is not None and got.seconds == 121 * STEP


def test_one_spike_is_not_work_that_later_stopped():
    assert job_eff.went_idle(pairs([100] + [0.2] * 200), 2.0, STEP) is None


def test_a_gap_ends_the_idle_run_rather_than_extending_it():
    stamped = pairs([90] * 100) + pairs([1] * 10, start=1_000_000 + 100 * STEP + 3600)
    got = job_eff.went_idle(stamped, 2.0, STEP)
    assert got is not None and got.seconds == 10 * STEP


def test_a_break_ends_the_idle_run_it_divides_and_names_where_the_rest_began():
    stamped = pairs([90] * 100 + [1] * 20)
    got = job_eff.went_idle(stamped, 2.0, STEP, breaks=frozenset({stamped[110][0]}))
    assert (got.at, got.seconds) == (stamped[110][0], 10 * STEP)


def test_a_break_divides_the_longest_idle_run():
    stamped = pairs([0.0] * 10)
    assert job_eff.longest_idle(stamped, 2.0, STEP) == 10 * STEP
    assert job_eff.longest_idle(stamped, 2.0, STEP, frozenset({stamped[6][0]})) == 6 * STEP


def test_the_bins_are_the_tiers_and_all_of_them_are_present():
    got = job_eff.distribution([50.0] * 10, Thresholds(), "GPU%")
    assert [name for name, _count in got] == list(TIER_NAMES)
    assert sum(count for _name, count in got) == 10


def test_every_bin_agrees_with_the_tier_the_verdict_is_taken_through():
    t = Thresholds()
    values = [0.0, 1.5, 2.0, 8.0, 12.0, 25.0, 45.0, 99.0]
    by_tier = {name: 0 for name in TIER_NAMES}
    for value in values:
        by_tier[t.tier("GPU%", value)] += 1
    assert job_eff.distribution(values, t, "GPU%") == [(n, by_tier[n]) for n in TIER_NAMES]


def test_a_floor_graded_metric_has_two_bins_not_five():
    got = job_eff.distribution([80.0, 120.0, 500.0], Thresholds(), "POWER_W")
    assert got == [("below", 1), ("at or above", 2)]


def test_a_metric_with_no_cutoff_has_nothing_for_a_bin_to_mean():
    assert job_eff.distribution([50.0] * 10, Thresholds(), "MEM%") == []
    assert job_eff.distribution([], Thresholds(), "GPU%") == []


def test_a_window_too_short_to_grade_says_so_and_suppresses():
    got = job_eff.qualifiers(n=6, expected=6, low=0.0, peak=97.0, swing=None,
                             pairs=5, limit=2.0)
    assert job_eff.THIN in got
    assert set(got) & set(job_eff.SUPPRESSING)


def test_a_job_younger_than_the_window_is_not_graded_over_it():
    assert job_eff.too_young(elapsed=5400, window=10800, unfinished=True) is True
    assert job_eff.too_young(elapsed=10800, window=10800, unfinished=True) is False
    assert job_eff.too_young(elapsed=14400, window=10800, unfinished=True) is False


def test_a_finished_job_is_judged_on_the_run_it_had():
    assert job_eff.too_young(elapsed=2400, window=10800, unfinished=False) is False


def test_no_window_is_no_floor():
    assert job_eff.too_young(elapsed=60, window=None, unfinished=True) is False


def test_an_unknown_elapsed_is_not_read_as_young():
    assert job_eff.too_young(elapsed=None, window=10800, unfinished=True) is False


def test_a_young_job_suppresses_and_leads_the_caveats():
    got = job_eff.qualifiers(n=90, expected=90, low=0.0, peak=0.5, swing=0.1,
                             pairs=89, limit=2.0, young=True)
    assert job_eff.YOUNG in got and set(got) & set(job_eff.SUPPRESSING)
    assert got[0] == job_eff.YOUNG, "worst first is the precedence: %s" % got


def test_half_a_window_measured_is_not_a_description_of_the_window():
    got = job_eff.qualifiers(n=100, expected=241, low=0.0, peak=90.0, swing=1.0,
                             pairs=99, limit=2.0)
    assert job_eff.SPARSE in got and set(got) & set(job_eff.SUPPRESSING)


def test_a_few_dropped_scrapes_qualify_rather_than_suppress():
    got = job_eff.qualifiers(n=200, expected=241, low=0.0, peak=90.0, swing=1.0,
                             pairs=199, limit=2.0)
    assert job_eff.GAPPY in got
    assert not set(got) & set(job_eff.SUPPRESSING)


def test_a_full_window_raises_no_coverage_caveat():
    got = job_eff.qualifiers(n=241, expected=241, low=0.0, peak=90.0, swing=1.0,
                             pairs=240, limit=2.0)
    assert job_eff.GAPPY not in got and job_eff.SPARSE not in got


def test_nothing_heard_lately_is_caught_even_at_full_coverage():
    got = job_eff.qualifiers(n=120, expected=120, low=0.0, peak=90.0, swing=1.0,
                             pairs=119, limit=2.0, newest_age=7200, step=STEP)
    assert job_eff.STALE in got


def test_a_signal_faster_than_its_sampler_has_no_reproducible_mean():
    assert job_eff.aliased(0.0, 100.0, 67.0, pairs=200) is True


def test_ordinary_training_with_a_periodic_sync_is_not_aliased():
    assert job_eff.aliased(20.0, 100.0, 20.0, pairs=200) is False


def test_a_signal_confined_to_one_band_is_not_judged_on_its_swing():
    assert job_eff.aliased(90.0, 95.0, 4.0, pairs=200) is False
    assert job_eff.aliased(50.0, 50.0, 0.0, pairs=200) is False


def test_too_few_jumps_to_take_a_median_of():
    assert job_eff.aliased(0.0, 100.0, 67.0, pairs=3) is False


def test_a_low_mean_on_a_series_that_peaked_is_flagged_as_having_run():
    assert job_eff.PEAKED in job_eff.qualifiers(
        n=200, expected=200, low=0.0, peak=100.0, swing=1.0, pairs=199, limit=2.0)
    assert job_eff.PEAKED not in job_eff.qualifiers(
        n=200, expected=200, low=0.0, peak=0.5, swing=0.1, pairs=199, limit=2.0)


def test_a_clean_steady_series_raises_nothing():
    assert job_eff.qualifiers(n=200, expected=200, low=60.0, peak=62.0, swing=0.5,
                              pairs=199, limit=2.0, newest_age=0) == [job_eff.PEAKED]


def test_a_cpu_busy_gpu_idle_job_is_wasteful_only_on_the_gpu_set():
    """CPU% is ceilinged at inefficient, so the overall verdict cannot reach wasteful."""
    bands = Thresholds()
    means = {"CPU%": 95.0, "GPU%": 0.4, "SM_ACT%": 0.2, "TENSOR%": 0.0, "DRAM%": 0.1}
    everything = job_eff.classify_metrics(list(means), bands)
    cards = job_eff.classify_metrics(list(means), bands, gpu_only=True)

    assert job_eff.classify(means, bands, columns=everything) == "inefficient"
    gpu_only = {m: v for m, v in means.items() if m in cards}
    assert job_eff.classify(gpu_only, bands, columns=cards) == "wasteful"


def test_the_gpu_keyword_does_not_move_the_ladder():
    bands = Thresholds()
    cards = {"GPU%": 0.4, "SM_ACT%": 0.2, "DRAM%": 0.1}
    columns = job_eff.classify_metrics(list(cards), bands, gpu_only=True)
    assert job_eff.classify(cards, bands, columns=columns) == \
        job_eff.classify(cards, bands, columns=list(cards))


def test_a_power_floor_lowers_the_gpu_verdict_the_same_way_it_lowers_the_other():
    bands = Thresholds()
    cards = {"GPU%": 90.0, "SM_ACT%": 90.0}
    columns = job_eff.classify_metrics(list(cards), bands, gpu_only=True)
    floored = job_eff.classify(cards, bands, {"POWER_W": 1.0}, columns=columns)
    assert floored == "inefficient", "POWER_W keeps its floor role for the GPU set too"


def test_trailing_idle_is_the_run_ending_at_the_newest_scrape():
    assert job_eff.trailing_idle(pairs([0.0] * 50 + [90] + [0.0] * 20), 2.0, STEP) == 19 * STEP


@pytest.mark.parametrize("samples,seconds", [
    (1, 0),
    (2, STEP),
    (180, 10740),
    (181, 10800),
    (182, 10860),
])
def test_the_run_is_timed_from_its_first_idle_sample_to_its_last(samples, seconds):
    assert job_eff.trailing_idle(pairs([90.0] + [0.0] * samples), 2.0, STEP) == seconds


def test_a_job_working_at_the_newest_scrape_has_no_trailing_idle():
    assert job_eff.trailing_idle(pairs([0.0] * 170 + [94]), 2.0, STEP) == 0


def test_a_gap_ends_the_trailing_idle_run():
    stamped = pairs([0.0] * 100) + pairs([0.0] * 10, start=1_000_000 + 100 * STEP + 3600)
    assert job_eff.trailing_idle(stamped, 2.0, STEP) == 9 * STEP


@pytest.mark.parametrize("newest,seconds", [(0.0, 3 * STEP), (90.0, 0)])
def test_the_trailing_idle_run_starts_no_earlier_than_a_break(newest, seconds):
    stamped = pairs([0.0] * 9 + [newest])
    assert job_eff.trailing_idle(stamped, 2.0, STEP, frozenset({stamped[6][0]})) == seconds
    assert job_eff.trailing_idle(stamped, 2.0, STEP, frozenset({stamped[9][0]})) == 0


def test_trailing_idle_without_a_cutoff_is_unknown():
    assert job_eff.trailing_idle(pairs([0.0] * 5), None, STEP) is None


def test_a_duplicated_series_cannot_double_the_idle_time():
    once = pairs([0.0] * 10)
    assert job_eff.trailing_idle(once + once, 2.0, STEP) == 9 * STEP


def test_a_stamp_counts_as_busy_when_any_copy_of_it_is_busy():
    twice = pairs([0.0] * 10) + pairs([0.0] * 9 + [90.0])
    assert job_eff.trailing_idle(twice, 2.0, STEP) == 0


def test_a_non_finite_sample_breaks_the_idle_run():
    values = pairs([0.0] * 5 + [float("nan")] + [0.0] * 3)
    assert job_eff.trailing_idle(values, 2.0, STEP) == 2 * STEP


@pytest.mark.parametrize("unknown", [float("nan"), float("inf"), None])
def test_an_unknown_newest_sample_leaves_the_run_unknown(unknown):
    newest = 1_000_000 + 5 * STEP
    assert job_eff.trailing_idle(pairs([0.0] * 5) + [(newest, unknown)], 2.0, STEP) is None


def test_a_busy_copy_of_a_stamp_outranks_an_unknown_one_and_that_an_idle_one():
    newest = 1_000_000 + 9 * STEP
    idle = pairs([0.0] * 10)
    assert job_eff.trailing_idle(idle + [(newest, float("nan"))], 2.0, STEP) is None
    assert job_eff.trailing_idle(idle + [(newest, float("nan")), (newest, 90.0)], 2.0,
                                 STEP) == 0
