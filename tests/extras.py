"""Skip markers for tests that need one of the optional extras."""

import importlib.util

import pytest


def _missing(module: str) -> bool:
    return importlib.util.find_spec(module) is None


needs_bokeh = pytest.mark.skipif(_missing("bokeh"), reason="needs the report extra (bokeh)")

needs_plotext = pytest.mark.skipif(_missing("plotext"), reason="needs the plot extra (plotext)")
