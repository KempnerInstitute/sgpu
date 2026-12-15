
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Footer, Header, Static
from textual.widgets import Tree as TreeWidget

from sgpu.view import naming, spark, stats
from sgpu.view import summary as jsummary
from sgpu.view import tree as jtree
from sgpu.view.chart import CAP, UnitChart, chart_data, leaf_units

FIELD_SEP = ", "


def wrap_fields(fields, width: int, sep: str = FIELD_SEP):
    if not fields:
        return []
    if width <= 0:
        return [sep.join(fields)]

    lines, current = [], ""
    for field in fields:
        if not current:
            current = field
        elif len(current) + len(sep) + len(field) <= width:
            current += sep + field
        else:
            lines.append(current + sep.rstrip())
            current = field
    lines.append(current)
    return lines


def samples_field(node) -> str:
    total = node.sample_count
    counts = [len(samples) for _label, samples in leaf_units(node)]
    counts = [count for count in counts if count]

    if len(counts) < 2:
        return "SAMPLES %d" % total
    low, high = min(counts), max(counts)
    if low == high:
        return "SAMPLES %d (%d x %d)" % (total, len(counts), low)
    return "SAMPLES %d (%d units)" % (total, len(counts))


def detail_lines(node, metrics, cells: int = 24, elapsed=None,
                 width: int = 0) -> list[str]:
    if node is None:
        return ["Nothing selected."]

    lines: list[str] = []

    if isinstance(node, jtree.SampleNode):
        lines.append("sample @ %s" % node.label)
        lines.append("")
        lines.append("%-12s %s" % ("EPOCH", node.epoch if node.epoch is not None else "-"))
        lines.append("%-12s %s" % ("TIME", stats.format_stamp(node.epoch)))
        lines.append("")
        for metric in metrics:
            lines.append("%-12s %s" % (metric, jtree.format_value(node.value(metric))))
        return lines

    fields: list[str] = []

    if isinstance(node, jtree.GpuNode):
        title = "GPU %s" % node.gpu
        fields.append("GPU_TYPE %s" % (naming.short_model(node.model) or "-"))
    elif isinstance(node, jtree.HostNode):
        title = "node %s" % node.node
        fields.append("GPUS %d" % len(node.gpus))
        fields.append("GPU_TYPE %s"
                      % (naming.joined_models(gpu.model for gpu in node.gpus) or "-"))
        fields.append("HOST ROWS %d" % len(node.host_samples))
    elif isinstance(node, jtree.JobNode):
        title = "job %s" % node.jobid
        fields.append("USER %s" % node.user)
        facts = (elapsed or {}).get(node.jobid) or {}
        if facts.get("partition"):
            fields.append("PARTITION %s" % facts["partition"])
        fields.append("NODES %d" % len(node.hosts))
        fields.append("GPUS %d" % node.gpu_count)
        models = naming.joined_models(
            gpu.model for host in node.hosts for gpu in host.gpus)
        if models:
            fields.append("GPU_TYPE %s" % models)
        if facts.get("elapsed"):
            fields.append("ELAPSED %s" % facts["elapsed"])
    elif isinstance(node, jtree.UserNode):
        title = "user %s" % node.user
        fields.append("JOBS %d" % len(node.jobs))
    elif isinstance(node, jtree.Tree):
        title = "selection"
        fields.append("USERS %d" % len(node.users))
        fields.append("JOBS %d" % node.job_count)
    else:
        return ["Nothing selected."]

    fields.append("SPAN %s" % stats.format_duration(stats.span_seconds(node)))
    fields.append(samples_field(node))
    bounds = stats.window(node)
    if bounds is not None:
        fields.append("SAMPLED %s" % stats.format_window(bounds))

    lines.append(title)
    lines.append("")
    lines.extend(wrap_fields(fields, width))
    lines.append("")

    lines.extend(stats.table_lines(node, metrics))
    lines.append("")

    for metric in metrics:
        lines.append(spark.spark_row(metric, stats.spark_values(node, metric), cells))
    return lines


def detail_spans(node, metrics, cells: int = 24, colors=None, elapsed=None,
                 width: int = 0):
    rows = detail_lines(node, metrics, cells, elapsed, width)
    if colors is None:
        return [[(line, "")] for line in rows]

    metrics = list(metrics)
    head, tail = rows[:len(rows) - len(metrics)], rows[len(rows) - len(metrics):]
    out = [[(line, "")] for line in head]

    for metric, line in zip(metrics, tail):
        mean = stats.stats_for(node, metric).mean if hasattr(node, "samples") else None
        style = ""
        if isinstance(mean, float):
            style = colors.for_value(metric, mean)
        first = next((i for i, ch in enumerate(line) if 0x2800 <= ord(ch) <= 0x28FF), -1)
        if first < 0 or not style:
            out.append([(line, "")])
            continue
        last = max(i for i, ch in enumerate(line) if 0x2800 <= ord(ch) <= 0x28FF)
        out.append([(line[:first], ""), (line[first:last + 1], style),
                    (line[last + 1:], "")])
    return out


def as_text(spans) -> Text:
    out = Text()
    for index, line in enumerate(spans):
        if index:
            out.append("\n")
        for text, style in line:
            out.append(text, style=style or None)
    return out


def footer_text(fetch, tree_) -> str:
    if fetch is None:
        return "no data"
    age = fetch.age()
    return "%s | fetched %ds ago | %d jobs, %d samples" % (
        fetch.selection or "selection", age, tree_.job_count, tree_.sample_count)


class ViewApp(App):
    CSS_PATH = "app.tcss"
    TITLE = "sgpu view"

    BINDINGS = [
        ("r", "refresh", "Refresh"),
        ("p", "toggle_chart", "Plot"),
        ("s", "toggle_summary", "Summary"),
        ("n", "next_metric", "Next metric"),
        ("N", "prev_metric", "Prev metric"),
        ("q", "quit", "Quit"),
        ("?", "help_panel", "Help"),
    ]

    def __init__(self, tree_: "jtree.Tree", fetch=None, refetch=None,
                 verdicts=None, reclassify=None, colors=None,
                 elapsed=None) -> None:
        super().__init__()
        self._view_tree = tree_
        self._view_fetch = fetch
        self._view_refetch = refetch
        self._view_models: dict[int, object] = {}
        self._view_seen: set = set()
        self._view_charting = False
        self._view_summarising = True
        self._view_summary_wanted = True
        self._view_verdicts = verdicts
        self._view_reclassify = reclassify
        self._view_colors = colors
        self._view_elapsed = elapsed or {}
        self._view_metric = 0
        self._view_selected = tree_
        self._view_selected_node = None
        self._view_generation = 0

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal():
            yield TreeWidget("selection", id="tree")
            with VerticalScroll(id="detail-pane"):
                yield Static("", id="detail")
        yield UnitChart(id="chart")
        with VerticalScroll(id="summary-pane"):
            yield Static("", id="summary")
        yield Static("", id="status")
        yield Footer()

    def on_mount(self) -> None:
        self._reload_widget()
        self._apply_panes()

    def _reload_widget(self) -> None:
        widget = self.query_one("#tree", TreeWidget)
        widget.clear()
        self._view_models.clear()
        self._view_seen.clear()

        widget.root.label = "selection"
        self._remember(widget.root, self._view_tree)

        if self._view_tree.is_empty:
            asked = getattr(self._view_fetch, "selection", "") or "this selection"
            widget.root.add_leaf("(nothing matched %s)" % asked)
        else:
            for user in self._view_tree.users:
                user_node = widget.root.add(user.label, expand=True)
                self._remember(user_node, user)
                for job in user.jobs:
                    job_node = user_node.add(job.label)
                    self._remember(job_node, job)
                    for host in job.hosts:
                        host_node = job_node.add(host.label)
                        self._remember(host_node, host)
                        for gpu in host.gpus:
                            gpu_node = host_node.add(gpu.label)
                            self._remember(gpu_node, gpu)

        widget.root.expand()
        widget.focus()
        self._update_status()
        self._show_detail(self._view_tree)

    def _remember(self, widget_node, model) -> None:
        self._view_models[id(widget_node)] = model

    def _model_for(self, widget_node):
        return self._view_models.get(id(widget_node))

    def on_tree_node_expanded(self, event) -> None:
        node = event.node
        if id(node) in self._view_seen:
            return
        model = self._model_for(node)

        samples = ()
        if isinstance(model, jtree.GpuNode):
            samples = model.gpu_samples
        elif isinstance(model, jtree.HostNode):
            samples = model.host_samples

        if samples:
            self._view_seen.add(id(node))
            for sample in samples:
                leaf = node.add_leaf(sample.label)
                self._remember(leaf, sample)

    def on_tree_node_highlighted(self, event) -> None:
        self._view_selected_node = event.node
        model = self._model_for(event.node)
        if model is None:
            return
        self._view_selected = model
        self._show_detail(self._view_selected)
        if self._view_charting:
            self._draw_chart()
        if self._view_summarising:
            self._draw_summary()
        self._update_status()

    def _show_detail(self, model) -> None:
        spans = detail_spans(model, self._view_tree.metrics, self._spark_cells(),
                             self._view_colors, self._view_elapsed,
                             self._detail_width())
        self.query_one("#detail", Static).update(as_text(spans))

    SPARK_MARGIN = 24

    def _spark_cells(self) -> int:
        try:
            width = self.query_one("#detail-pane").size.width
        except Exception:
            return 24
        return max(8, min(60, width - self.SPARK_MARGIN))

    def _detail_width(self) -> int:
        try:
            return max(0, self.query_one("#detail-pane").size.width - 2)
        except Exception:
            return 0

    def on_resize(self, event) -> None:
        self._show_detail(self._view_selected)
        if self._view_summarising:
            self._draw_summary()

    def _update_status(self) -> None:
        text = footer_text(self._view_fetch, self._view_tree)
        if self._view_summarising:
            group = jsummary.jobs_under(self._summary_scope())
            if group:
                text = "%s | summary of %d job%s" % (
                    text, len(group), "" if len(group) == 1 else "s")
                if self._view_verdicts is None:
                    text += " (no verdicts: needs sgpu scope)"
        if self._view_charting:
            metrics = self._view_tree.metrics
            if metrics:
                text = "%s | plot %s [%d/%d]" % (
                    text, metrics[self._view_metric % len(metrics)],
                    self._view_metric % len(metrics) + 1, len(metrics))
        self.query_one("#status", Static).update(text)

    def action_refresh(self) -> None:
        if self._view_refetch is None:
            self.notify("no live source: this tree was loaded from a file",
                        severity="warning")
            return
        self.query_one("#status", Static).update("refreshing...")
        self._view_generation += 1
        self._refresh_worker(self._view_generation)

    @work(thread=True, exclusive=True)
    def _refresh_worker(self, generation: int) -> None:
        """Fetches and builds one refresh; only the newest refresh asked for is applied.

        Canceling a thread worker does not stop its thread, so a superseded refresh still
        finishes, and its result is dropped by generation when it arrives.
        """
        try:
            fetch = self._view_refetch()
            built = jtree.build(list(fetch.columns), list(fetch.rows))
            verdicts = self._view_reclassify(fetch) if self._view_reclassify else None
        except Exception as exc:
            self.call_from_thread(self._refresh_failed, generation, exc)
            return
        self.call_from_thread(self._refresh_done, generation, fetch, built, verdicts)

    def _refresh_done(self, generation: int, fetch, built, verdicts=None) -> None:
        if generation != self._view_generation:
            return
        self._view_fetch = fetch
        self._view_tree = built
        self._view_verdicts = verdicts
        self._view_selected = built
        self._reload_widget()
        if self._view_charting:
            self._draw_chart()
        if self._view_summarising:
            self._draw_summary()

    def _refresh_failed(self, generation: int, exc: BaseException) -> None:
        if generation != self._view_generation:
            return
        self._update_status()
        self.notify("refresh failed: %s: %s" % (type(exc).__name__, exc),
                    severity="error")

    def action_toggle_chart(self) -> None:
        self._view_charting = not self._view_charting
        self._apply_panes()

    def action_next_metric(self) -> None:
        self._cycle_metric(1)

    def action_prev_metric(self) -> None:
        self._cycle_metric(-1)

    def _cycle_metric(self, step: int) -> None:
        metrics = self._view_tree.metrics
        if not self._view_charting or not metrics:
            return
        self._view_metric = (self._view_metric + step) % len(metrics)
        self._draw_chart()
        self._update_status()

    def _draw_chart(self) -> None:
        metrics = self._view_tree.metrics
        if not metrics:
            return
        metric = metrics[self._view_metric % len(metrics)]
        palette = self._view_colors.chart_palette if self._view_colors else None
        self.query_one("#chart", UnitChart).show(
            chart_data(self._view_selected, metric, cap=CAP, palette=palette))

    def action_toggle_summary(self) -> None:
        self._view_summary_wanted = not self._view_summary_wanted
        if self._view_summary_wanted:
            self._view_charting = False
        self._apply_panes()

    def _apply_panes(self) -> None:
        self._view_summarising = self._view_summary_wanted and not self._view_charting

        self.query_one("#chart", UnitChart).display = self._view_charting
        self.query_one("#summary-pane").display = self._view_summarising

        if self._view_charting:
            self._draw_chart()
        if self._view_summarising:
            self.call_after_refresh(self._draw_summary)

        self._show_detail(self._view_selected)
        self._update_status()

    def _summary_scope(self):
        node = self._view_selected_node
        while node is not None:
            model = self._model_for(node)
            if model is not None and jsummary.jobs_under(model):
                return model
            node = node.parent
        return self._view_tree

    def _draw_summary(self) -> None:
        try:
            width = self.query_one("#summary-pane").size.width
        except Exception:
            width = 0
        spans = jsummary.summary_spans(self._summary_scope(), self._view_tree.metrics,
                                       self._view_verdicts, self._view_colors,
                                       width=width)
        self.query_one("#summary", Static).update(as_text(spans))

    def action_help_panel(self) -> None:
        self.notify("arrows/enter navigate - p plot - s summary - n/N metric - "
                    "r refresh - q quit. Samples load when you open a GPU or node.")
