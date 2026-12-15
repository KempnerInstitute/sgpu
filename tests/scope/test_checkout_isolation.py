import os
import pathlib

from sgpu.scope import config as scope_config
from sgpu.store import settings as store_settings
from sgpu.sweep import settings as sweep_settings
from sgpu.view import settings as view_settings

CHECKOUT = pathlib.Path(__file__).resolve().parents[2]


def _searched() -> list:
    old = [*scope_config.legacy_config_pairs(), *sweep_settings.legacy_config_pairs(),
           *view_settings.legacy_config_pairs()]
    return [*scope_config.config_search_paths(), *store_settings.config_search_paths(),
            *sweep_settings.config_search_paths(), *sweep_settings.health_config_paths(),
            *view_settings.config_search_paths(), *(path for pair in old for path in pair)]


def test_no_tool_searches_the_checkout_or_the_directory_pytest_started_in(request):
    """Every place a tool looks for its configuration, or for an old one, lies outside both."""
    forbidden = {str(CHECKOUT), str(request.config.invocation_params.dir)}
    reached = sorted(path for path in map(os.path.abspath, map(str, _searched()))
                     if any(path == top or path.startswith(top + os.sep) for top in forbidden))
    assert not reached, reached
