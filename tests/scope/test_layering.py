import ast
import importlib.util
import pathlib

import pytest

from tests.imported import imported_modules

SRC = pathlib.Path(__file__).resolve().parents[2] / "src" / "sgpu" / "scope"

LEAVES = {"errors", "limits", "models", "ownership", "units"}
POLICY = {"config", "metrics", "job_eff", "source", "policy"}
COLLECTORS = {"jobstats", "cpu", "nvml", "dcgm", "slurm", "running", "timeseries",
              "extra_metric", "job_ave_stats", "rows"}
RENDER = {"report", "plot", "jsonout"}

STORAGE = {"store", "store_worker"}

BACKENDS = {"sources"}

COLLECTS_WHILE_RENDERING: set = set()

ENTRY = {"prometheus", "select", "cli", "probe"}

RENDER_REACHES_UP = {("plot", "cli")}


def imports_of(stem: str, top_level=False) -> set:
    """The package modules ``stem`` imports, by stem, absolute or relative at any level."""
    return {name.split(".")[2]
            for name in imported_modules(SRC / (stem + ".py"), "sgpu.scope", top_level)
            if name.startswith("sgpu.scope.")}


def names_taken(stem: str) -> set:
    """Each name ``stem`` takes by a from-import of the package or a module in it, in any form."""
    named = set()
    for node in ast.walk(ast.parse((SRC / (stem + ".py")).read_text())):
        if isinstance(node, ast.ImportFrom):
            base = importlib.util.resolve_name("." * node.level + (node.module or ""),
                                               "sgpu.scope")
            if base == "sgpu.scope" or base.startswith("sgpu.scope."):
                named |= {alias.name for alias in node.names}
    return named


def module_stems():
    return sorted(p.stem for p in SRC.glob("*.py") if not p.stem.startswith("__"))


def test_every_module_is_placed_in_a_layer():
    placed = LEAVES | POLICY | COLLECTORS | RENDER | STORAGE | BACKENDS | ENTRY
    assert set(module_stems()) == placed


@pytest.mark.parametrize("stem", sorted(COLLECTORS))
def test_no_collector_imports_the_render_layer(stem):
    assert not imports_of(stem) & RENDER


@pytest.mark.parametrize("stem", sorted(RENDER))
def test_the_render_layer_does_not_query_prometheus(stem):
    assert "prometheus" not in imports_of(stem)


def test_no_render_module_collects():
    offenders = {s for s in RENDER if "prometheus" in imports_of(s)}
    assert offenders == COLLECTS_WHILE_RENDERING == set()


def test_the_render_layer_reaches_an_entry_module_only_for_the_plot_defaults():
    """plot.default_args takes the plot subcommand's option defaults from cli, so the two never
    differ (test_plot checks that they agree). It reads options only: it neither collects nor
    queries. It imports cli inside the function, so importing plot loads no CLI, and outside
    the tests its one caller is cli itself."""
    reached = {(stem, entry) for stem in RENDER for entry in imports_of(stem) & ENTRY}
    assert reached <= RENDER_REACHES_UP, reached
    on_import = {stem for stem in RENDER if imports_of(stem, top_level=True) & ENTRY}
    assert not on_import, on_import


STORAGE_NAMES = {"JobRecord", "Selection", "jobstats_metrics", "jobstats_detail",
                 "jobstats_per_node", "jobstats_capacity", "decode_admin_comment",
                 "narrow_stats", "gpu_ids_in", "gpu_count", "nodes_in"}


@pytest.mark.parametrize("stem", sorted(RENDER))
def test_the_render_layer_does_not_name_the_scheduler_or_the_storage(stem):
    named = names_taken(stem)
    assert not named & STORAGE_NAMES, (
        "%s.py names %s -- take a models.JobRow instead"
        % (stem, ", ".join(sorted(named & STORAGE_NAMES))))


@pytest.mark.parametrize("stem", sorted(LEAVES))
def test_leaves_import_nothing_from_the_package(stem):
    assert not imports_of(stem)


def test_job_eff_renders_nothing():
    assert not imports_of("job_eff") & (RENDER | {"prometheus"})


def test_the_verdict_policy_neither_renders_nor_queries():
    assert not imports_of("policy") & (RENDER | STORAGE | {"prometheus", "select"})


@pytest.mark.parametrize("stem", sorted(STORAGE))
def test_the_store_imports_no_renderer(stem):
    assert not (imports_of(stem) & RENDER)


@pytest.mark.parametrize("stem", sorted(STORAGE))
def test_the_store_does_not_reach_the_client(stem):
    assert "prometheus" not in imports_of(stem)
