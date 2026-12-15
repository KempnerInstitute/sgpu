import pytest

from sgpu.scope import cpu, dcgm, metrics
from sgpu.scope.dcgm import DERIVED_COLUMNS

ROLES = (metrics.WORST, metrics.MEMORY)


def test_worst_metrics_reproduce_the_old_tuple_in_print_order():
    assert metrics.headers_with_role(metrics.WORST) == ("GPU%", "SM_ACT%", "POWER_W", "CPU%")


def test_memory_covers_the_two_the_old_skip_list_named():
    assert {"GMEM%", "MEM%"} <= set(metrics.headers_with_role(metrics.MEMORY))


def test_memory_also_covers_the_cgroup_columns_that_used_to_slip_through():
    memory = set(metrics.headers_with_role(metrics.MEMORY))
    assert {"CACHE%", "MEM_USED%"} <= memory


@pytest.mark.parametrize("header,slug,tag", [
    ("GPU%", "GPU", "gpu"),
    ("SM_ACT%", "SM", "sm"),
    ("POWER_W", "POWER", "pw"),
    ("CPU%", "CPU", "cpu"),
])
def test_label_and_tag_reproduce_the_old_slug_and_share_tables(header, slug, tag):
    assert metrics.label(header) == slug
    assert metrics.share_tag(header) == tag


def test_an_uncatalogued_header_falls_back_instead_of_raising():
    assert metrics.label("WIDGET%") == "WIDGET"
    assert metrics.share_tag("WIDGET%") == "widget"
    assert metrics.spec_for("WIDGET%") is None


def test_a_derived_column_resolves_like_a_queried_one():
    assert metrics.spec_for("GMEM%") is not None
    assert metrics.has_role("GMEM%", metrics.MEMORY)


def test_votable_keeps_percentages_and_drops_memory():
    assert metrics.votable(["GPU%", "GMEM%", "SM_ACT%", "MEM%"]) == ["GPU%", "SM_ACT%"]


def test_votable_drops_watts_on_the_percent_test():
    assert "POWER_W" not in metrics.votable(["GPU%", "POWER_W"])


def test_votable_preserves_the_order_given():
    assert metrics.votable(["DRAM%", "GPU%", "SM_ACT%"]) == ["DRAM%", "GPU%", "SM_ACT%"]


def test_votable_keeps_an_unknown_percentage_column():
    assert "WIDGET%" in metrics.votable(["WIDGET%"])


def test_a_cpu_only_series_with_cache_votes_only_on_cpu():
    got = metrics.votable(["CPU%", "CPU_USER%", "CPU_SYS%", "CACHE%"])
    assert "CACHE%" not in got and "CPU%" in got


def test_headers_are_unique_across_every_family():
    headers = [s.header for s in dcgm.catalog().all_specs] + [d.header for d in DERIVED_COLUMNS] \
        + [c.header for c in cpu.catalog().metrics]
    assert len(headers) == len(set(headers))


def test_a_column_offered_by_two_exporters_resolves_to_one():
    candidates = [s for s in dcgm.catalog().metrics if s.column == "GPU%"]
    assert {s.family for s in candidates} == {"nvml", "dcgm"}
    assert len([s for s in dcgm.catalog().all_specs if s.column == "GPU%"]) == 1


def test_every_role_used_in_the_catalog_is_a_declared_one():
    used = set()
    for spec in metrics.catalog().specs:
        used |= set(getattr(spec, "roles", frozenset()))
    assert used <= set(ROLES), "undeclared role(s): %s" % (used - set(ROLES))


def test_every_declared_role_is_actually_carried_by_something():
    for role in ROLES:
        assert metrics.with_role(role), "no metric carries %r" % role


def test_the_catalog_spans_all_three_sources():
    headers = {s.header for s in metrics.catalog().specs}
    assert {"SM_ACT%", "GPU%", "GMEM%", "CPU%"} <= headers


def test_has_role_is_false_for_an_unknown_header_rather_than_raising():
    assert metrics.has_role("NOSUCH%", metrics.MEMORY) is False


def test_on_gpu_separates_the_card_metrics_from_the_host_ones():
    for header in ("GPU%", "SM_ACT%", "TENSOR%", "DRAM%", "GMEM%", "POWER_W"):
        assert metrics.on_gpu(header) is True, header
    for header in ("CPU%", "MEM%"):
        assert metrics.on_gpu(header) is False, header


def test_on_gpu_needs_positive_evidence_so_an_unknown_header_is_not_a_gpu_one():
    assert metrics.on_gpu("NOSUCH%") is False


def test_the_gpu_vote_set_is_the_four_card_percentages():
    from sgpu.scope import job_eff

    columns = ["GPU%", "SM_ACT%", "TENSOR%", "DRAM%", "CPU%", "MEM%", "GMEM%", "POWER_W"]
    assert job_eff.classify_metrics(columns, None, gpu_only=True) == [
        "GPU%", "SM_ACT%", "TENSOR%", "DRAM%"]


def test_the_gpu_vote_set_narrows_after_eff_vote_never_before():
    from sgpu.scope import job_eff
    from sgpu.scope.config import Thresholds

    columns = ["GPU%", "SM_ACT%", "CPU%"]
    only_cpu = Thresholds(vote=["CPU%"])
    assert job_eff.classify_metrics(columns, only_cpu) == ["CPU%"]
    assert job_eff.classify_metrics(columns, only_cpu, gpu_only=True) == [], (
        "a vote list naming no GPU metric leaves nothing to grade, which is no-data "
        "rather than the excluded metric coming back")
