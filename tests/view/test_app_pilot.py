import pytest

pytest.importorskip("textual", reason="needs textual")

from textual.widgets import Static
from textual.widgets import Tree as TreeWidget

from sgpu.view import tree as jtree
from sgpu.view.app import ViewApp
from sgpu.view.collect import Fetch

from .conftest import gpu_percent_sample


def _app(sample):
    built = jtree.build(*sample)
    columns, rows = sample
    fetch = Fetch(columns=tuple(columns), rows=tuple(rows),
                  fetched_at=1755612100, selection="fixture")
    return ViewApp(built, fetch=fetch), built


def _fetch_for(built, sample):
    columns, rows = sample
    return Fetch(columns=tuple(columns), rows=tuple(rows),
                 fetched_at=1755612100, selection="fixture")


@pytest.mark.asyncio
async def test_the_app_mounts_and_builds_the_four_upper_levels(sample):
    app, built = _app(sample)
    async with app.run_test() as pilot:
        widget = app.query_one("#tree", TreeWidget)
        users = widget.root.children
        assert [str(node.label) for node in users] == ["alice", "bala"]

        bala = users[1]
        assert [str(n.label) for n in bala.children] == ["36822372", "36822401_3", "36822401_10"]

        job = bala.children[0]
        assert [str(n.label) for n in job.children] == ["holygpu7c26103", "holygpu7c26104"]

        host = job.children[0]
        assert [str(n.label) for n in host.children] == ["GPU 0 H100", "GPU 1 H100"]
        await pilot.pause()


@pytest.mark.asyncio
async def test_samples_are_absent_until_the_gpu_is_expanded(sample):
    app, built = _app(sample)
    async with app.run_test() as pilot:
        widget = app.query_one("#tree", TreeWidget)
        gpu = widget.root.children[1].children[0].children[0].children[0]

        assert len(gpu.children) == 0
        gpu.expand()
        await pilot.pause()
        assert len(gpu.children) == 3


@pytest.mark.asyncio
async def test_re_expanding_does_not_duplicate_the_samples(sample):
    app, built = _app(sample)
    async with app.run_test() as pilot:
        widget = app.query_one("#tree", TreeWidget)
        gpu = widget.root.children[1].children[0].children[0].children[0]

        for _ in range(3):
            gpu.expand()
            await pilot.pause()
            gpu.collapse()
            await pilot.pause()
        gpu.expand()
        await pilot.pause()

        assert len(gpu.children) == 3


@pytest.mark.asyncio
async def test_the_detail_pane_tracks_the_cursor(sample):
    app, built = _app(sample)
    async with app.run_test() as pilot:
        detail = app.query_one("#detail", Static)
        first = str(detail.content)

        await pilot.press("down")
        await pilot.pause()
        second = str(detail.content)

        assert first != second
        assert "user" in second or "alice" in second


@pytest.mark.asyncio
async def test_the_status_line_reports_the_selection_and_counts(sample):
    app, built = _app(sample)
    async with app.run_test() as pilot:
        status = str(app.query_one("#status", Static).content)
        assert "fixture" in status
        assert "4 jobs" in status
        await pilot.pause()


@pytest.mark.asyncio
async def test_an_empty_tree_says_so_instead_of_showing_an_empty_pane():
    app = ViewApp(jtree.build([], []), fetch=None)
    async with app.run_test() as pilot:
        widget = app.query_one("#tree", TreeWidget)
        labels = [str(n.label) for n in widget.root.children]
        assert labels == ["(nothing matched this selection)"]
        assert str(app.query_one("#status", Static).content) == "no data"
        await pilot.pause()


@pytest.mark.asyncio
async def test_refresh_on_a_file_loaded_tree_warns_instead_of_failing(sample):
    app, built = _app(sample)
    async with app.run_test() as pilot:
        await pilot.press("r")
        await pilot.pause()
        assert app.is_running


@pytest.mark.asyncio
async def test_refresh_replaces_the_tree_when_a_source_is_present(sample):
    columns, rows = sample
    built = jtree.build(columns, rows)

    alice_rows = tuple(r for r in rows if r["USER"] == "alice")
    later = Fetch(columns=tuple(columns), rows=alice_rows,
                  fetched_at=1755612500, selection="refreshed")

    app = ViewApp(built, fetch=Fetch(columns=tuple(columns), rows=tuple(rows),
                                        fetched_at=1755612100, selection="fixture"),
                     refetch=lambda: later)
    async with app.run_test() as pilot:
        await pilot.press("r")
        for _ in range(20):
            await pilot.pause()
            if "refreshed" in str(app.query_one("#status", Static).content):
                break

        status = str(app.query_one("#status", Static).content)
        assert "refreshed" in status
        widget = app.query_one("#tree", TreeWidget)
        assert [str(n.label) for n in widget.root.children] == ["alice"]


@pytest.mark.asyncio
@pytest.mark.parametrize("older_fails", [False, True], ids=["returns", "fails"])
async def test_a_superseded_refresh_finishing_last_leaves_the_newer_one_shown(sample,
                                                                            older_fails):
    import asyncio
    import threading

    columns, rows = sample
    newer = Fetch(columns=tuple(columns), rows=tuple(r for r in rows if r["USER"] == "bala"),
                  fetched_at=1755612600, selection="newer")
    older = Fetch(columns=tuple(columns), rows=tuple(r for r in rows if r["USER"] == "alice"),
                  fetched_at=1755612500, selection="older")
    asked, release = threading.Event(), threading.Event()
    calls = []

    def refetch():
        calls.append(len(calls))
        if len(calls) > 1:
            return newer
        asked.set()
        release.wait(10)
        if older_fails:
            raise RuntimeError("the older refresh failed")
        return older

    app = ViewApp(jtree.build(columns, rows), refetch=refetch,
                  fetch=Fetch(columns=tuple(columns), rows=tuple(rows),
                              fetched_at=1755612100, selection="fixture"))
    finished, notes = [], []
    async with app.run_test() as pilot:
        done, failed = app._refresh_done, app._refresh_failed

        def record_done(*args):
            done(*args)
            finished.append(next(a.selection for a in args if isinstance(a, Fetch)))

        def record_failed(*args):
            failed(*args)
            finished.append("failed")

        app._refresh_done, app._refresh_failed = record_done, record_failed
        app.notify = lambda message, **kwargs: notes.append(message)

        await pilot.press("r")
        assert await asyncio.to_thread(asked.wait, 10), "the first refresh never started"
        await pilot.press("r")
        for _ in range(100):
            await pilot.pause(0.02)
            if finished:
                break
        assert finished == ["newer"]

        release.set()
        for _ in range(100):
            await pilot.pause(0.02)
            if len(finished) == 2:
                break
        assert finished == ["newer", "failed" if older_fails else "older"]

        status = str(app.query_one("#status", Static).content)
        assert "newer" in status and "older" not in status, status
        widget = app.query_one("#tree", TreeWidget)
        assert [str(n.label) for n in widget.root.children] == ["bala"]
        assert notes == [], notes


@pytest.mark.asyncio
async def test_the_plot_pane_is_hidden_until_p(sample):
    from sgpu.view.chart import UnitChart

    app, built = _app(sample)
    async with app.run_test() as pilot:
        chart = app.query_one("#chart", UnitChart)
        assert chart.display is False
        assert chart.data is None

        await pilot.press("p")
        await pilot.pause()
        assert chart.display is True
        assert chart.data is not None

        await pilot.press("p")
        await pilot.pause()
        assert chart.display is False


@pytest.mark.asyncio
async def test_n_cycles_the_charted_metric_and_the_status_line_follows(sample):
    from textual.widgets import Static

    from sgpu.view.chart import UnitChart

    app, built = _app(sample)
    async with app.run_test() as pilot:
        await pilot.press("p")
        await pilot.pause()
        chart = app.query_one("#chart", UnitChart)
        status = app.query_one("#status", Static)

        first = chart.data.metric
        assert first == built.metrics[0]
        assert "[1/%d]" % len(built.metrics) in str(status.content)

        await pilot.press("n")
        await pilot.pause()
        assert chart.data.metric == built.metrics[1]
        assert "[2/%d]" % len(built.metrics) in str(status.content)

        await pilot.press("N")
        await pilot.pause()
        assert chart.data.metric == built.metrics[0]


@pytest.mark.asyncio
async def test_cycling_wraps_in_both_directions(sample):
    from sgpu.view.chart import UnitChart

    app, built = _app(sample)
    async with app.run_test() as pilot:
        await pilot.press("p")
        await pilot.pause()
        chart = app.query_one("#chart", UnitChart)

        await pilot.press("N")
        await pilot.pause()
        assert chart.data.metric == built.metrics[-1]

        await pilot.press("n")
        await pilot.pause()
        assert chart.data.metric == built.metrics[0]


@pytest.mark.asyncio
async def test_the_chart_follows_the_cursor(sample):
    from textual.widgets import Tree as TreeWidget

    from sgpu.view.chart import UnitChart

    app, built = _app(sample)
    async with app.run_test() as pilot:
        widget = app.query_one("#tree", TreeWidget)
        await pilot.press("p")
        await pilot.pause()
        chart = app.query_one("#chart", UnitChart)

        bala = widget.root.children[1]
        bala.expand()
        await pilot.pause()
        job = bala.children[0]
        job.expand()
        await pilot.pause()
        host = job.children[0]
        widget.select_node(host)
        await pilot.pause()
        await pilot.pause()

        assert [s.label for s in chart.data.series] == ["GPU 0 H100", "GPU 1 H100"]

        widget.select_node(host.children[0])
        await pilot.pause()
        await pilot.pause()
        assert [s.label for s in chart.data.series] == ["GPU 0 H100"]


@pytest.mark.asyncio
async def test_cycling_while_the_plot_is_closed_changes_nothing(sample):
    from sgpu.view.chart import UnitChart

    app, built = _app(sample)
    async with app.run_test() as pilot:
        await pilot.press("n")
        await pilot.press("n")
        await pilot.pause()

        await pilot.press("p")
        await pilot.pause()
        assert app.query_one("#chart", UnitChart).data.metric == built.metrics[0]


@pytest.mark.asyncio
async def test_the_detail_pane_shows_stats_and_sparklines(sample):
    from textual.widgets import Static

    app, built = _app(sample)
    async with app.run_test() as pilot:
        await pilot.pause()
        pane = str(app.query_one("#detail", Static).content)

        assert "METRIC" in pane and "MEAN" in pane and "LAST" in pane
        assert any(0x2800 <= ord(ch) <= 0x28FF for ch in pane)


@pytest.mark.asyncio
async def test_an_empty_tree_does_not_break_the_plot_keys():
    from sgpu.view import tree as jtree
    from sgpu.view.chart import UnitChart

    app = ViewApp(jtree.build([], []), fetch=None)
    async with app.run_test() as pilot:
        await pilot.press("p")
        await pilot.press("n")
        await pilot.pause()
        assert app.is_running
        assert app.query_one("#chart", UnitChart).data is None


@pytest.mark.asyncio
async def test_the_tree_holds_focus_so_the_arrow_keys_reach_it(sample):
    from textual.widgets import Tree as TreeWidget

    app, built = _app(sample)
    async with app.run_test() as pilot:
        assert app.focused is app.query_one("#tree", TreeWidget)
        await pilot.press("down")
        await pilot.pause()
        assert str(app.query_one("#tree", TreeWidget).cursor_node.label) == "alice"


def _verdicts_for(built):
    from sgpu.view import collect
    from sgpu.view import summary as jsummary

    jobids = [job.jobid for job in jsummary.jobs_under(built)]
    return collect.Verdicts(
        labels={j: ("wasteful" if i == 0 else "good") for i, j in enumerate(jobids)},
        means={}, bands={j: {"GPU%": "BAD" if i == 0 else "GOOD"}
                         for i, j in enumerate(jobids)},
        ranks={j: float(i) for i, j in enumerate(jobids)}, voting=("GPU%",))


@pytest.mark.asyncio
async def test_the_summary_is_the_home_view_and_s_closes_it(sample):
    from textual.widgets import Static

    built = jtree.build(*sample)
    app = ViewApp(built, fetch=_fetch_for(built, sample),
                     verdicts=_verdicts_for(built))
    async with app.run_test() as pilot:
        pane = app.query_one("#summary-pane")
        for _ in range(3):
            await pilot.pause()
        assert pane.display is True
        text = str(app.query_one("#summary", Static).content)
        assert "utilization (mean of 4 jobs)" in text
        assert "wasteful" in text
        assert "GOOD" in text

        await pilot.press("s")
        await pilot.pause()
        assert pane.display is False

        await pilot.press("s")
        for _ in range(3):
            await pilot.pause()
        assert pane.display is True


@pytest.mark.asyncio
async def test_the_summary_and_the_plot_do_not_share_the_screen(sample):
    from sgpu.view.chart import UnitChart

    built = jtree.build(*sample)
    app = ViewApp(built, fetch=_fetch_for(built, sample),
                     verdicts=_verdicts_for(built))
    async with app.run_test() as pilot:
        for _ in range(3):
            await pilot.pause()
        await pilot.press("p")
        await pilot.pause()
        assert app.query_one("#chart", UnitChart).display is True
        assert app.query_one("#summary-pane").display is False

        await pilot.press("p")
        for _ in range(3):
            await pilot.pause()
        assert app.query_one("#chart", UnitChart).display is False
        assert app.query_one("#summary-pane").display is True

        await pilot.press("s")
        await pilot.pause()
        await pilot.press("p")
        await pilot.pause()
        await pilot.press("p")
        await pilot.pause()
        assert app.query_one("#summary-pane").display is False
        assert app.query_one("#chart", UnitChart).display is False


@pytest.mark.asyncio
async def test_selecting_a_card_summarises_its_job_not_nothing(sample):
    from textual.widgets import Static
    from textual.widgets import Tree as TreeWidget

    built = jtree.build(*sample)
    app = ViewApp(built, fetch=_fetch_for(built, sample),
                     verdicts=_verdicts_for(built))
    async with app.run_test() as pilot:
        widget = app.query_one("#tree", TreeWidget)
        for _ in range(3):
            await pilot.pause()

        bala = widget.root.children[1]
        bala.expand()
        await pilot.pause()
        job = bala.children[0]
        job.expand()
        await pilot.pause()
        host = job.children[0]
        host.expand()
        await pilot.pause()

        widget.select_node(host.children[0])
        await pilot.pause()
        await pilot.pause()

        text = str(app.query_one("#summary", Static).content)
        assert "No jobs in this selection." not in text
        assert "mean of 1 job" in text
        assert "36822372" in text


@pytest.mark.asyncio
async def test_the_status_line_names_the_summary_scope(sample):
    from textual.widgets import Static

    built = jtree.build(*sample)
    app = ViewApp(built, fetch=_fetch_for(built, sample),
                     verdicts=_verdicts_for(built))
    async with app.run_test() as pilot:
        for _ in range(3):
            await pilot.pause()
        assert "summary of 4 jobs" in str(app.query_one("#status", Static).content)


@pytest.mark.asyncio
async def test_without_verdicts_the_summary_says_so(sample):
    from textual.widgets import Static

    built = jtree.build(*sample)
    app = ViewApp(built, fetch=_fetch_for(built, sample), verdicts=None)
    async with app.run_test() as pilot:
        for _ in range(3):
            await pilot.pause()
        assert "needs sgpu scope" in str(app.query_one("#summary", Static).content)
        assert "no verdicts" in str(app.query_one("#status", Static).content)


@pytest.mark.asyncio
async def test_a_wide_terminal_gets_the_two_column_summary(sample):
    from textual.widgets import Static

    built = jtree.build(*sample)
    app = ViewApp(built, fetch=_fetch_for(built, sample),
                     verdicts=_verdicts_for(built))
    async with app.run_test(size=(130, 40)) as pilot:
        for _ in range(4):
            await pilot.pause()
        text = str(app.query_one("#summary", Static).content)
        assert any("utilization" in line and "worst first" in line
                   for line in text.splitlines())


@pytest.mark.asyncio
async def test_a_narrow_terminal_stacks_the_summary(sample):
    from textual.widgets import Static

    built = jtree.build(*sample)
    app = ViewApp(built, fetch=_fetch_for(built, sample),
                     verdicts=_verdicts_for(built))
    async with app.run_test(size=(80, 40)) as pilot:
        for _ in range(4):
            await pilot.pause()
        text = str(app.query_one("#summary", Static).content)
        assert "utilization" in text and "worst first" in text
        assert not any("utilization" in line and "worst first" in line
                       for line in text.splitlines())


@pytest.mark.asyncio
async def test_the_summary_carries_jobscopes_styles_not_markup(sample):
    from textual.widgets import Static

    class FakeColors:
        chart_palette = (196, 46)

        def for_value(self, metric, value):
            return "color(196)"

        def for_label(self, label):
            return "red"

        def for_band(self, band):
            return "green"

    built = jtree.build(*sample)
    app = ViewApp(built, fetch=_fetch_for(built, sample),
                     verdicts=_verdicts_for(built), colors=FakeColors())
    async with app.run_test(size=(130, 40)) as pilot:
        for _ in range(4):
            await pilot.pause()
        content = app.query_one("#summary", Static).content
        text = str(content)

        assert "color(196)" not in text
        assert "[red]" not in text and "[/" not in text
        assert "utilization" in text and "wasteful" in text


@pytest.mark.asyncio
async def test_the_chart_takes_its_hues_from_jobscopes_plot_palette(sample):
    from sgpu.view.chart import PALETTE, UnitChart

    class FakeColors:
        chart_palette = (99, 100, 101)

        def for_value(self, metric, value):
            return ""

        def for_label(self, label):
            return ""

        def for_band(self, band):
            return ""

    built = jtree.build(*sample)
    app = ViewApp(built, fetch=_fetch_for(built, sample), colors=FakeColors())
    async with app.run_test() as pilot:
        await pilot.press("p")
        await pilot.pause()
        chart = app.query_one("#chart", UnitChart)
        assert chart.data.series[0].color == 99
        assert chart.data.series[0].color != PALETTE[0]


@pytest.mark.asyncio
async def test_without_colors_the_panes_still_draw(sample):
    from textual.widgets import Static

    built = jtree.build(*sample)
    app = ViewApp(built, fetch=_fetch_for(built, sample),
                     verdicts=_verdicts_for(built), colors=None)
    async with app.run_test(size=(130, 40)) as pilot:
        for _ in range(4):
            await pilot.pause()
        assert "utilization" in str(app.query_one("#summary", Static).content)


@pytest.mark.asyncio
async def test_a_series_too_large_to_plot_is_left_out_of_the_chart():
    from sgpu.view.chart import UnitChart

    app, _built = _app(gpu_percent_sample({"1": ["1.7e308", "-1.7e308"], "2": ["NaN", "inf"],
                                           "3": ["40", "60"]}))
    async with app.run_test() as pilot:
        await pilot.press("p")
        await pilot.pause()
        chart = app.query_one("#chart", UnitChart)
        assert [line.label for line in chart.data.series] == ["u/3 n1:0"]
        assert chart.data.title == "GPU%  (1 left out: too large to plot)"


@pytest.mark.asyncio
async def test_the_chart_hands_plotext_nothing_it_cannot_scale(sample):
    from sgpu.view.chart import ChartData, Run, Series, UnitChart

    inf = float("inf")
    unscalable = ChartData(metric="GPU%", title="GPU%", shown=2, total=2, ylim=(0.0, inf),
                           series=(Series(label="nonfinite", color=196,
                                          runs=(Run((0.0, 1.0), (inf, -inf)),)),
                                   Series(label="too large", color=46,
                                          runs=(Run((0.0, 1.0), (1.7e308, -1.7e308)),))))
    app, _built = _app(sample)
    async with app.run_test() as pilot:
        await pilot.press("p")
        await pilot.pause()
        chart = app.query_one("#chart", UnitChart)
        chart.show(unscalable)
        await pilot.pause()
        assert chart.data is unscalable
