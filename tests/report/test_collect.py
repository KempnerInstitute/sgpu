import pathlib

import pytest

from sgpu.report import collect, settings, window
from tests.imported import imported_modules


def test_this_package_issues_no_queries_of_its_own():
    root = pathlib.Path(collect.__file__).parent
    for path in sorted(root.glob("*.py")):
        names = imported_modules(path, "sgpu.report")
        for banned in ("requests", "urllib.request", "http.client"):
            assert not any(str(n) == banned or str(n).startswith(banned + ".")
                           for n in names), "%s imports %s" % (path.name, banned)


def _cfg():
    from sgpu.scope import config
    return config.load_config(None)


def test_the_render_options_widen_the_dcgm_block_as_all_metrics_does():
    from sgpu.scope import report as R

    cfg = _cfg()
    def width(all_metrics):
        selection = settings.Selection(jobids=("1",), all_metrics=all_metrics)
        options = collect._render_options(cfg, selection, folded=True)
        specs = list(cfg.metrics.extended if all_metrics else cfg.metrics.summary)
        return len(R.cols_for(R.summary_columns(specs, options.show_ids),
                              options.view, options.show_dcgm))

    assert width(True) == 43, "the --all-metrics block did not widen"
    assert width(False) == 18


def test_the_options_say_how_the_numbers_were_reduced():
    cfg = _cfg()
    selection = settings.Selection(jobids=("1",))
    assert collect._render_options(cfg, selection, folded=True).time_weighted is True
    assert collect._render_options(cfg, selection, folded=False).time_weighted is False


def test_colour_is_asked_for_and_can_actually_be_produced():
    options = collect._render_options(_cfg(), settings.Selection(jobids=("1",)), folded=True)
    assert options.color is True
    assert options.thresholds is not None


def test_show_drives_the_renderers_own_gates():
    cfg = _cfg()
    for show, has_bars in (("table", False), ("plot", True), ("both", True)):
        selection = settings.Selection(jobids=("1",), show=show)
        options = collect._render_options(cfg, selection, folded=True)
        assert options.plot_avgeff is has_bars, show
    assert collect._render_options(cfg, settings.Selection(jobids=("1",), show="table"),
                                   folded=True).sections == ()
    assert collect.SHOW_GATES["plot"][2] is True, "--show plot must be the footer_only case"
    assert collect.SHOW_GATES["both"][2] is False


def test_a_real_zero_survives_the_cell_parser():
    assert collect._float("") is None and collect._float("nonsense") is None
    assert collect._float("0") == 0.0, "a real zero must survive"


CSV = (
    "JOBID,USER,EPOCH,TIME,NODE,GPU,MODEL,GPU%,ENERGY_kWh\n"
    "1,alice,1000,t,n1,0,H100,10,\n"
    "1,alice,1060,t,n1,0,H100,20,0.5\n"
    "1,alice,1120,t,n1,0,H100,30,0.6\n"
    "1,alice,1000,t,n1,1,H100,40,\n"
)


def test_the_csv_becomes_one_series_per_unit_and_metric():
    got, _rows, columns = collect._read_csv(CSV, window.Slice())
    keys = sorted((s.gpu, s.metric) for s in got)
    assert keys == [("0", "ENERGY_kWh"), ("0", "GPU%"), ("1", "ENERGY_kWh"), ("1", "GPU%")]
    gpu0 = next(s for s in got if s.gpu == "0" and s.metric == "GPU%")
    assert gpu0.values == [10.0, 20.0, 30.0]
    assert "GPU%" in columns


@pytest.mark.parametrize("gap", ["", "nan"], ids=["blank", "invalid"])
def test_an_empty_or_an_invalid_cell_is_a_gap_not_a_zero(gap):
    text = CSV.replace("H100,10,\n", "H100,10,%s\n" % gap)
    got, _rows, _cols = collect._read_csv(text, window.Slice())
    energy = next(s for s in got if s.gpu == "0" and s.metric == "ENERGY_kWh")
    assert energy.values == [None, 0.5, 0.6]


def test_the_slice_is_applied_against_each_runs_own_span():
    got, _rows, _cols = collect._read_csv(CSV, window.parse(":1m"))
    gpu0 = next(s for s in got if s.gpu == "0" and s.metric == "GPU%")
    assert gpu0.stamps == [1000, 1060], gpu0.stamps


def test_the_stats_see_exactly_the_window_the_series_do():
    series, rows, _cols = collect._read_csv(CSV, window.parse(":1m"))
    drawn = {s for one in series for s in one.stamps}
    summarized = {int(r["EPOCH"]) for r in rows}
    assert drawn == summarized, (sorted(drawn), sorted(summarized))
    assert 1120 not in summarized, "the slice did not reach the stats rows"


def test_the_csv_footers_never_become_samples():
    series, rows, _cols = collect._read_csv(CSV + "Mean,,,,,,,42,0.5\n", window.Slice())
    assert all(r["JOBID"] == "1" for r in rows), rows
    assert all(s.jobid == "1" for s in series)


def test_the_stats_are_scopes_own_tables_at_both_levels():
    from sgpu.scope import config
    _series, rows, columns = collect._read_csv(CSV, window.Slice())
    text = collect._stats(rows, columns, config.load_config(None), None)
    assert "Per GPU" in text and "Per node" in text
    for header in ("MIN", "MEAN", "MAX", "LAST"):
        assert header in text, header
    assert "NODE:GPU" in text, "the GPU level did not identify its units"
    assert collect.STATS_LEVELS == ("gpu", "node")


def test_an_empty_csv_is_an_empty_answer_rather_than_a_raise():
    assert collect._read_csv("", window.Slice()) == ([], [], [])
    series, rows, _cols = collect._read_csv("JOBID,USER,EPOCH\n", window.Slice())
    assert (series, rows) == ([], [])
    assert collect._read_csv("nonsense\nrows\n", window.Slice()) == ([], [], [])
    assert collect._stats([], [], None, None) == ""


START = 1_000_000


def _csv(cards):
    """A combined CSV of job 1: ``cards`` maps a GPU id to the offsets it has a sample at."""
    lines = ["JOBID,USER,EPOCH,TIME,NODE,GPU,MODEL,GPU%"]
    for gpu, offsets in cards.items():
        lines += ["1,alice,%d,t,n1,%s,H100,50" % (START + offset, gpu) for offset in offsets]
    return "\n".join(lines) + "\n"


def _sliced(monkeypatch, text, ts):
    """The first and last offset each card keeps of ``text``, through the report's own fetch.

    Slurm says job 1 ran from START for two hours; the series fetch writes ``text``.
    """
    from sgpu.scope import select
    from sgpu.scope.slurm import JobRecord

    record = JobRecord(jobid="1", state="COMPLETED", name="train", runtime="02:00:00",
                       nodes="1", gpus=2, stats={}, start=START, end=START + 7200,
                       duration=7200, jobid_raw="1", cluster="c", user="alice")
    monkeypatch.setattr(select, "select_jobs", lambda selection, timeout: (["1"], "1 job"))
    monkeypatch.setattr(select, "fetch", lambda jobids, timeout, **_kw: {"1": record})
    monkeypatch.setattr(select, "_finished_series", lambda *args, **kwargs: iter(()))
    monkeypatch.setattr(select, "combined_timeseries",
                        lambda series, specs, options, out=None: out.write(text))
    series, _rows, _cols = collect._series(
        collect._request(settings.Selection(jobids=("1",)), _cfg()), _cfg(),
        settings.Selection(jobids=("1",)), window.parse(ts), None)
    return {s.gpu: (s.stamps[0] - START, s.stamps[-1] - START) for s in series}


def test_a_card_whose_samples_start_late_is_sliced_from_the_jobs_start(monkeypatch):
    every_5m = range(0, 7201, 300)
    late = range(600, 7201, 300)
    got = _sliced(monkeypatch, _csv({"0": every_5m, "1": late}), "30m:90m")
    assert got == {"0": (1800, 5400), "1": (1800, 5400)}, got


@pytest.mark.parametrize("ts,expected", [
    (":30m", (300, 1800)),
    ("30m", (5400, 6900)),
    ("30m:90m", (1800, 5400)),
])
def test_a_slice_is_measured_from_the_jobs_bounds_when_its_endpoints_have_no_sample(
        monkeypatch, ts, expected):
    inner = range(300, 6901, 300)
    got = _sliced(monkeypatch, _csv({"0": inner, "1": inner}), ts)
    assert got == {"0": expected, "1": expected}, got


def test_a_running_jobs_last_minutes_end_now_not_at_its_newest_sample():
    from sgpu.scope.job_eff import JobRuntime
    runtimes = {"1": JobRuntime(7200, True, START)}
    text = _csv({"0": range(0, 6601, 300), "1": range(600, 6001, 300)})
    series, _rows, _cols = collect._read_csv(text, window.parse("30m"), runtimes,
                                             START + 7200)
    got = {s.gpu: (s.stamps[0] - START, s.stamps[-1] - START) for s in series}
    assert got == {"0": (5400, 6600), "1": (5400, 6000)}, got


def test_without_the_jobs_bounds_every_card_is_sliced_against_the_jobs_samples():
    text = _csv({"0": range(0, 7201, 300), "1": range(600, 7201, 300)})
    series, _rows, _cols = collect._read_csv(text, window.parse("30m:90m"))
    got = {s.gpu: (s.stamps[0] - START, s.stamps[-1] - START) for s in series}
    assert got == {"0": (1800, 5400), "1": (1800, 5400)}, got


def test_no_slice_keeps_every_sample_even_outside_the_jobs_bounds():
    from sgpu.scope.job_eff import JobRuntime
    runtimes = {"1": JobRuntime(5400, False, START + 600, START + 6000)}
    series, _rows, _cols = collect._read_csv(_csv({"0": range(0, 7201, 300)}), window.Slice(),
                                             runtimes, START + 9000)
    assert len(series[0].stamps) == 25


def test_a_bare_jobid_reaches_sacct_rather_than_squeue():
    from sgpu.scope.select import JOBIDS, RUNNING

    class Cfg:
        defaults = None
    bare = collect._request(settings.Selection(jobids=("1",), explicit_mode=False), Cfg())
    assert bare.mode == JOBIDS

    named = collect._request(
        settings.Selection(jobids=("1",), mode="running", explicit_mode=True), Cfg())
    assert named.mode == RUNNING, "an explicitly named mode was overridden"


def test_the_series_take_the_host_metrics_of_the_timeseries_view(monkeypatch, tmp_path):
    from sgpu.scope import config, select
    path = tmp_path / "c.toml"
    path.write_text('[metrics]\nsummary = ["gpu", "cpu"]\n'
                    'timeseries = ["gpu", "cpu_user"]\n')
    cfg = config.load_config(str(path))
    captured = {}

    def emit(request, cfg, timeout, workers, specs, step, options, out=None):
        captured["headers"] = ([s.header for s in specs],
                               [s.header for s in options.cgroup_specs])
        return {}

    monkeypatch.setattr(select, "emit_timeseries", emit)
    selection = settings.Selection(jobids=("1",))
    collect._series(collect._request(selection, cfg), cfg, selection, window.Slice(), None)
    assert captured["headers"] == (["GPU%"], ["CPU_USER%"])


class _CpuTimeDown:
    """Running job 7 on one card of node01, whose CPU-time query times out."""

    sampling_period = 60

    def query(self, query, at, timeout=None):
        if "cgroup_cpu_total_seconds{" in query:
            raise RuntimeError("query timed out")
        if "nvidia_gpu_jobId" in query:
            return [{"metric": {"uuid": "U0", "host": "node01:9445", "minor_number": "0"},
                     "value": [at, "7"]}]
        if "cgroup_" in query:
            return [{"metric": {"host": "node01:9306", "jobid": "7"}, "value": [at, "2"]}]
        return [{"metric": {"uuid": "U0", "UUID": "U0"}, "value": [at, "0.9"]}]


def test_the_averaged_table_gives_no_grade_when_a_cpu_query_of_a_running_job_failed(
        monkeypatch):
    from sgpu.scope import select

    job = {"jobid": "7", "user": "alice", "node": "node01", "name": "train",
           "start_epoch": 1000, "elapsed_seconds": 100}
    monkeypatch.setattr(select, "fetch_jobs", lambda sel, t: {7: dict(job)})
    monkeypatch.setattr(select, "client_from_config", lambda cfg, t: _CpuTimeDown())
    monkeypatch.setattr("sgpu.scope.extra_metric.collect", lambda jobids, timeout, **_kw: {})
    cfg, selection = _cfg(), settings.Selection(user="alice")
    text, _context, jobs = collect._averaged(collect._request(selection, cfg), cfg, selection,
                                             None)
    assert jobs == 1
    assert ("Efficiency: unknown: the cgroup_cpu_total_seconds query failed: RuntimeError: "
            "query timed out, so CPU% is unknown.") in text
