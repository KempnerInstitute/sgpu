"""Names that frameworks reach by name, so Vulture cannot see them being used.

Vulture reads this file with the code (``[tool.vulture]`` in pyproject.toml); nothing imports
or runs it. Each attribute access marks one name as used:

- Python calls a module ``__getattr__`` for missing attributes (PEP 562).
- Click calls the ``format_*`` methods that the command and group classes override.
- Textual reads ``CSS_PATH``, ``TITLE`` and ``BINDINGS`` and dispatches ``on_*`` handlers
  and ``action_*`` methods by name.
- Bokeh serializes the model properties that the report figures set.
- pytest reads a test module's ``pytestmark``.
- The console scripts of pyproject.toml name their entry functions.

Typer commands and callbacks and pytest fixtures are registered by their decorators, which
``ignore_decorators`` covers.
"""

from bokeh.models import Axis, Grid, HoverTool, Legend, Plot, Title

import sgpu
from sgpu.cli import LazyRoot, subcommand_main
from sgpu.scope.cli import ScopeCommand, ScopeGroup, ScopeReportCommand
from sgpu.sweep.cli import RawEpilogCommand, RawEpilogGroup, SweepGroup
from sgpu.view.app import ViewApp
from sgpu.view.cli import ViewGroup
from tests.scope import test_plot_run

sgpu.__getattr__

subcommand_main

test_plot_run.pytestmark

LazyRoot.format_commands
SweepGroup.format_commands
ScopeReportCommand.format_options
ScopeCommand.format_options
ScopeGroup.format_help_text
ScopeGroup.format_epilog
RawEpilogCommand.format_epilog
RawEpilogGroup.format_epilog
ViewGroup.format_epilog

ViewApp.CSS_PATH
ViewApp.TITLE
ViewApp.BINDINGS
ViewApp.on_mount
ViewApp.on_resize
ViewApp.on_tree_node_expanded
ViewApp.on_tree_node_highlighted
ViewApp.action_refresh
ViewApp.action_toggle_chart
ViewApp.action_next_metric
ViewApp.action_prev_metric
ViewApp.action_toggle_summary
ViewApp.action_help_panel

Plot.outline_line_color
Axis.major_label_text_font_size
Axis.axis_label_text_font_size
Axis.axis_line_color
Axis.major_tick_line_color
Axis.minor_tick_line_color
Grid.grid_line_color
Grid.grid_line_alpha
Legend.label_text_color
Legend.label_text_font_size
Legend.border_line_color
Legend.click_policy
Legend.background_fill_alpha
HoverTool.tooltips
Title.text_font_size
