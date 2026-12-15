
import pytest

from sgpu.view import collect

from .conftest import FIXTURES

FIXTURE = str(FIXTURES / "ts_sample.csv")


@pytest.mark.parametrize("name", ["ts_sample.csv", "live_onejob.csv"])
def test_parse_agrees_with_jobscopes_own_parser(name):
    import io

    from sgpu.scope import plot

    text = (FIXTURES / name).read_text()

    mine_columns, mine_rows = collect.parse(text)
    theirs_columns, theirs_rows = plot.parse_csv(io.StringIO(text))

    assert mine_columns == list(theirs_columns)
    assert mine_rows == list(theirs_rows)


def test_footer_rows_are_dropped_by_name(sample):
    _columns, rows = sample
    jobids = {row["JOBID"] for row in rows}
    assert "Mean" not in jobids
    assert "Jobs" not in jobids
    assert not any(j.startswith("Stat") for j in jobids)


def test_an_empty_string_parses_to_nothing_rather_than_raising():
    assert collect.parse("") == ([], [])
    assert collect.parse("   \n  \n") == ([], [])


def test_parse_csv_really_does_raise_on_empty_input():
    import io

    from sgpu.scope import plot
    with pytest.raises(Exception):
        plot.parse_csv(io.StringIO(""))


def test_the_required_surfaces_are_all_present():
    from sgpu.view import preflight
    assert preflight.missing_surfaces() == []


def test_a_selection_becomes_a_request_without_overwriting_the_elapsed_floor():
    from sgpu.scope.select import Request

    default = Request().min_elapsed
    built = collect._request(collect.Selection())
    assert built.min_elapsed == default

    asked = collect._request(collect.Selection(min_elapsed=1800))
    assert asked.min_elapsed == 1800


def _scope_cfg(**changes):
    import dataclasses as dc

    from sgpu.scope import config
    base = config.load_config()
    return dc.replace(base, defaults=dc.replace(base.defaults, **changes))


def test_an_unset_view_floor_takes_scopes_floor_for_the_mode():
    cfg = _scope_cfg(min_elapsed="45m", running_min_elapsed="0s")
    assert collect._request(collect.Selection(mode="running"), cfg).min_elapsed == 0
    assert collect._request(collect.Selection(mode="finished"), cfg).min_elapsed == 2700


def test_views_own_floor_beats_scopes():
    cfg = _scope_cfg(running_min_elapsed="0s")
    asked = collect._request(collect.Selection(mode="running", min_elapsed=600), cfg)
    assert asked.min_elapsed == 600


def test_named_jobs_are_left_to_scopes_own_handling():
    from sgpu.scope.select import Request
    cfg = _scope_cfg(running_min_elapsed="0s", min_elapsed="45m")
    built = collect._request(collect.Selection(mode="running", jobids=("1",)), cfg)
    assert built.min_elapsed == Request().min_elapsed


def test_the_timeseries_spec_list_is_used_not_the_summary_one():
    from sgpu.scope import config
    cfg = config.load_config()
    options, specs = collect._options(cfg, collect.Selection())

    assert list(specs) == list(cfg.metrics.timeseries)
    assert options.csv is True
    assert options.header is True
    assert options.combined is True


def test_the_timeseries_host_list_is_used_not_the_summary_one(tmp_path):
    from sgpu.scope import config
    path = tmp_path / "c.toml"
    path.write_text('[metrics]\nsummary = ["gpu", "cpu"]\n'
                    'timeseries = ["gpu", "cpu_user"]\n')
    options, specs = collect._options(config.load_config(str(path)), collect.Selection())
    assert [s.header for s in specs] == ["GPU%"]
    assert [s.header for s in options.cgroup_specs] == ["CPU_USER%"]


def test_the_timeslice_threshold_table_is_used_for_a_window():
    from sgpu.scope import config
    cfg = config.load_config()
    options, _specs = collect._options(cfg, collect.Selection())
    assert options.thresholds is getattr(cfg, "timeslice_thresholds", None)


@pytest.mark.parametrize("name", ["ts_sample.csv", "live_onejob.csv"])
def test_stats_agree_with_jobscopes_own_reducer(name):
    import io

    from sgpu.scope import plot as jplot
    from sgpu.scope.report import RenderOptions, timeseries_stats
    from sgpu.view import stats as jvstats
    from sgpu.view import tree as jvtree

    text = (FIXTURES / name).read_text()

    columns, rows = jplot.parse_csv(io.StringIO(text))
    buf = io.StringIO()
    timeseries_stats(rows, jplot.metric_cols(columns),
                     RenderOptions(csv=True, header=True), out=buf, level="gpu")

    header, *lines = [line.split(",") for line in buf.getvalue().splitlines()]
    at = {column: index for index, column in enumerate(header)}
    theirs = {}
    for cells in lines:
        if len(cells) == len(header) and cells[at["METRIC"]]:
            key = (cells[at["JOBID"]] if "JOBID" in at else "", cells[at["NODE:GPU"]],
                   cells[at["METRIC"]])
            theirs[key] = tuple(float(cells[at[stat]])
                                for stat in ("N", "MIN", "MEAN", "MAX", "LAST"))
    assert theirs, "sgpu scope produced no stats rows for %s" % name

    built = jvtree.build(*collect.parse(text))
    checked = 0
    for user in built.users:
        for job in user.jobs:
            for host in job.hosts:
                for gpu in host.gpus:
                    unit = "%s:%s" % (host.node, gpu.gpu)
                    for metric in built.metrics:
                        expected = theirs.get((job.jobid if "JOBID" in at else "", unit,
                                               metric))
                        if expected is None:
                            continue
                        stat = jvstats.stats_for(gpu, metric)
                        assert stat.reported, "%s %s" % (unit, metric)
                        mine = (stat.n, stat.minimum, stat.mean,
                                stat.maximum, stat.last)
                        assert all(round(a, 1) == round(b, 1)
                                   for a, b in zip(expected, mine)), (
                            "%s %s: sgpu scope %s, gpuviz %s" % (unit, metric, expected, mine))
                        checked += 1
    assert checked, "no (unit, metric) pairs lined up for %s" % name


def test_a_whole_card_and_a_mig_slice_on_one_node_are_both_reported():
    import io

    from sgpu.scope import plot as jplot
    from sgpu.scope.report import RenderOptions, timeseries_stats

    text = ("JOBID,USER,EPOCH,TIME,NODE,GPU,MODEL,GPU%\n"
            "7,alice,1000,t,n1,0.1,A100-MIG,10\n"
            "7,alice,1000,t,n1,0,A100,30\n"
            "7,alice,1060,t,n1,0.1,A100-MIG,12\n"
            "7,alice,1060,t,n1,0,A100,32\n")
    columns, rows = jplot.parse_csv(io.StringIO(text))
    buf = io.StringIO()
    timeseries_stats(rows, jplot.metric_cols(columns), RenderOptions(csv=True, header=True),
                     out=buf, level="gpu")
    stats = [line.split(",")[:4] for line in buf.getvalue().splitlines()[1:]]
    assert stats == [["n1:0", "GPU%", "2", "30.0"], ["n1:0.1", "GPU%", "2", "10.0"]]


def test_the_request_takes_its_state_default_from_the_config():
    from sgpu.scope import config

    cfg = config.load_config()
    configured = cfg.defaults.state
    assert configured, "this cluster's config sets no default state; test is moot"

    request = collect._request(collect.Selection(mode="finished"), cfg)
    assert request.state == configured

    asked = collect._request(collect.Selection(mode="finished", state="failed"), cfg)
    assert asked.state == "failed"


def test_an_unbounded_finished_request_gets_the_configured_day_window():
    from sgpu.scope import config

    cfg = config.load_config()
    request = collect._request(collect.Selection(mode="finished"), cfg)
    assert request.days == cfg.defaults.days

    for bounded in (collect.Selection(mode="finished", days=7),
                    collect.Selection(mode="finished", lastn=5),
                    collect.Selection(mode="finished", starttime="2026-08-01")):
        built = collect._request(bounded, cfg)
        assert built.days == bounded.days


def test_the_window_flags_reach_the_request():
    request = collect._request(collect.Selection(
        mode="finished", lastn=5, starttime="2026-08-01", endtime="2026-08-10"))
    assert (request.lastn, request.starttime, request.endtime) == (
        5, "2026-08-01", "2026-08-10")


def test_classify_labels_match_jobscopes_own_eff(tmp_path):
    import csv
    import io

    from sgpu.scope import config as jconfig
    from sgpu.scope import plot as jplot
    from sgpu.scope.report import RenderOptions, classify_units

    columns = ["JOBID", "USER", "EPOCH", "TIME", "NODE", "GPU", "MODEL",
               "GPU%", "SM_ACT%", "TENSOR%", "CPU%"]
    rows = []
    for index in range(6):
        epoch = 1700000000 + 60 * index
        rows.append(dict(zip(columns, ["900001", "busy", str(epoch), "", "n1", "0",
                                       "A100", "99.0", "85.0", "40.0", "80.0"])))
        rows.append(dict(zip(columns, ["900002", "idle", str(epoch), "", "n2", "0",
                                       "A100", "0.0", "0.0", "0.0", "0.0"])))

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(columns)
    for row in rows:
        writer.writerow([row[c] for c in columns])
    text = buf.getvalue()

    cfg = jconfig.load_config()
    options = RenderOptions(csv=True, header=True, combined=True,
                            thresholds=getattr(cfg, "timeslice_thresholds", None))
    theirs = {v.key[0]: v.label
              for v in classify_units(rows, columns, options, level="job").verdicts}

    parsed_columns, parsed_rows = collect.parse(text)
    fetch = collect.Fetch(columns=tuple(parsed_columns), rows=tuple(parsed_rows),
                          fetched_at=0, selection="synthetic")
    mine = collect.classify(fetch)

    assert mine is not None
    assert theirs, "sgpu scope classified nothing; the fixture is wrong"
    for jobid, label in theirs.items():
        assert mine.label_for(jobid) == label, jobid

    assert len(set(theirs.values())) > 1, theirs
    assert jplot.grade("GPU%", 0.0, options.thresholds) == "red"


SM_ACT_TIMED_OUT = "the SM_ACT% range query failed: query timed out"


def _idle_fetch(failed):
    """Two idle jobs whose SM_ACT% cells are blank, as after a query that answered nothing or
    one that failed, as ``failed`` says."""
    columns = ("JOBID", "USER", "EPOCH", "TIME", "NODE", "GPU", "MODEL", "GPU%", "SM_ACT%",
               "CPU%")
    rows = tuple(dict(zip(columns, [jobid, "alice", str(1700000000 + 60 * index), "", "n1",
                                    gpu, "A100", "0.0", "", "0.0"]))
                 for index in range(6) for jobid, gpu in (("900001", "0"), ("900002", "1")))
    return collect.Fetch(columns=columns, rows=rows, fetched_at=0, selection="synthetic",
                         failed=failed)


def test_a_job_whose_voting_metric_failed_shows_no_data_with_the_reason_never_a_grade():
    from sgpu.view import summary, tree

    answered = collect.classify(_idle_fetch({}))
    assert answered.label_for("900002") == answered.label_for("900001") != "no-data"
    fetch = _idle_fetch({"900002": {"SM_ACT%": SM_ACT_TIMED_OUT}})
    verdicts = collect.classify(fetch)
    assert verdicts.label_for("900001") == answered.label_for("900001")
    assert (verdicts.label_for("900002"), verdicts.reason_for("900002")) == (
        "no-data", "a query failed: " + SM_ACT_TIMED_OUT)
    built = tree.build(list(fetch.columns), list(fetch.rows))
    text = "\n".join(summary.summary_lines(built, built.metrics, verdicts))
    assert "no-data (a query failed: %s)" % SM_ACT_TIMED_OUT in text


def test_classify_returns_none_rather_than_raising_on_an_empty_fetch():
    assert collect.classify(collect.Fetch(columns=(), rows=(), fetched_at=0)) is None


def test_the_colours_are_jobscopes_own():
    from sgpu.scope import config as jconfig
    from sgpu.scope import plot as jplot

    cfg = jconfig.load_config()
    colors = collect.colors()
    assert colors is not None

    assert colors.chart_palette == tuple(cfg.plot.palette)

    for label in ("wasteful", "inefficient", "needs improvement", "average", "good"):
        assert colors.for_label(label) == cfg.palette.for_tier(label), label
    assert colors.for_label(collect.Verdicts.NO_DATA) == ""

    thresholds = cfg.timeslice_thresholds
    for metric in ("GPU%", "SM_ACT%", "TENSOR%", "CPU%"):
        for value in (0.0, 5.0, 15.0, 30.0, 99.0):
            assert colors.for_value(metric, value) == jplot.grade(
                metric, value, thresholds, cfg.palette), (metric, value)

    for band, bucket in (("GOOD", "green"), ("OK", "yellow"), ("BAD", "red")):
        assert colors.for_band(band) == cfg.palette.for_bucket(bucket), band


def test_the_band_name_comes_from_the_bucket_not_the_colour():
    from sgpu.scope import config as jconfig

    cfg = jconfig.load_config()
    thresholds = cfg.timeslice_thresholds

    assert collect._bucket_of(thresholds, "GPU%", 0.0) == "BAD"
    assert collect._bucket_of(thresholds, "GPU%", 15.0) == "OK"
    assert collect._bucket_of(thresholds, "GPU%", 90.0) == "GOOD"
    assert cfg.palette.for_tier("wasteful") == cfg.palette.for_tier("inefficient")


def test_slurm_facts_are_empty_for_a_finished_selection():
    assert collect.slurm_facts_by_job(
        collect.Selection(mode="finished", user="nobody", days=1)) == {}


def test_short_model_agrees_with_jobscopes_own():
    from sgpu.scope.report import short_gpu_model
    from sgpu.view import naming

    for model in ("NVIDIA A100-SXM4-80GB", "NVIDIA A40", "NVIDIA H100 80GB HBM3",
                  "H200", "Quadro RTX 6000", "NVIDIA RTX 6000 Ada Generation",
                  "Tesla V100-PCIE-32GB", "NVIDIA L40S", "A100-MIG",
                  "nvidia_h100_80gb_hbm3", "", None, "weird thing", "GRID T4-8Q"):
        assert naming.short_model(model) == short_gpu_model(model), model


NAMED = ["36836940"]


def _fetch_with(monkeypatch, jobids=tuple(NAMED), mode="running", raises=None,
                explicit_mode=False):
    seen = []

    def fake(request, cfg, timeout, workers, specs, step, options, out=None, failed=None):
        if request.running and seen:
            raise AssertionError("a running request was sent again after %s" % seen)
        seen.append((request.mode, list(request.jobids)))
        if raises is not None and len(seen) == 1:
            raise raises
        out.write("JOBID,STAMP,GPU%\n1,2026-08-02T00:00:00,50\n")

    monkeypatch.setattr("sgpu.scope.select.emit_timeseries", fake)
    sel = collect.Selection(mode=mode, jobids=tuple(jobids), explicit_mode=explicit_mode)
    try:
        collect.fetch(sel)
        return seen, None
    except Exception as exc:
        return seen, exc


def test_named_ids_that_are_not_running_fall_back_to_the_historical_view(monkeypatch, capsys):
    from sgpu.scope.errors import NoRunningJob
    seen, err = _fetch_with(monkeypatch, raises=NoRunningJob("no running job matches 1"))
    assert err is None, err
    assert seen == [("running", NAMED), ("finished", NAMED)], (
        "the fetch was not retried as a finished request for the same jobs")
    assert capsys.readouterr().err.strip().endswith("reading the historical view instead")


def test_a_selection_without_ids_is_not_retried(monkeypatch):
    from sgpu.scope.errors import NoRunningJob
    seen, err = _fetch_with(monkeypatch, jobids=(),
                            raises=NoRunningJob("no running job matches"))
    assert isinstance(err, NoRunningJob)
    assert len(seen) == 1, "a selection with no ids was retried"


def test_a_finished_selection_is_not_retried(monkeypatch):
    from sgpu.scope.errors import NoRunningJob
    seen, err = _fetch_with(monkeypatch, mode="finished",
                            raises=NoRunningJob("no running job matches"))
    assert isinstance(err, NoRunningJob)
    assert len(seen) == 1


def test_any_other_refusal_still_propagates(monkeypatch):
    from sgpu.scope.errors import ScopeError
    seen, err = _fetch_with(monkeypatch, raises=ScopeError("squeue timed out"))
    assert isinstance(err, ScopeError)
    assert len(seen) == 1, "an unrelated refusal was retried as a finished query"


def test_no_running_job_is_still_a_scope_error():
    from sgpu.scope.errors import NoRunningJob, ScopeError
    assert issubclass(NoRunningJob, ScopeError)


def test_an_explicitly_named_running_mode_is_not_second_guessed(monkeypatch):
    from sgpu.scope.errors import NoRunningJob
    seen, err = _fetch_with(monkeypatch, explicit_mode=True,
                            raises=NoRunningJob("no running job matches 1"))
    assert isinstance(err, NoRunningJob), "an explicitly named mode was overridden"
    assert len(seen) == 1, "the fetch was retried despite the mode being named"


def test_an_inferred_running_mode_is_still_corrected(monkeypatch):
    from sgpu.scope.errors import NoRunningJob
    seen, err = _fetch_with(monkeypatch, explicit_mode=False,
                            raises=NoRunningJob("no running job matches 1"))
    assert err is None, err
    assert seen == [("running", NAMED), ("finished", NAMED)]
