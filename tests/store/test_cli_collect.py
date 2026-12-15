import math
import os
import pathlib
import sqlite3
import time
import types
from contextlib import closing

import pytest

from sgpu.scope import config as jconfig
from sgpu.scope import cpu, dcgm, select, store
from sgpu.scope.errors import ScopeError
from sgpu.scope.prometheus import PrometheusClient
from sgpu.scope.report import RenderOptions
from sgpu.scope.slurm import JobRecord
from sgpu.store import cli, collect
from tests.digits import year_spelled

JULY = 1_782_864_000
AUGUST = 1_785_542_400


class _Run:
    def __init__(self, raw, start, end):
        self.jobid, self.jobid_raw = str(raw), raw
        self.start, self.end, self.duration = start, end, end - start
        self.gpus, self.unfinished = 1, False
        self.state, self.partition, self.user = "COMPLETED", "kempner", "alice"
        self.account, self.gpu_model, self.nodes = "kempner_lab", "NVIDIA H200", "1"
        self.qos = "normal"
        self.submitted, self.eligible = start - 3600, start - 1800
        self.timelimit, self.timelimit_s = "1-00:00:00", 86400
        self.cpus, self.mem_bytes = 16, 64 * 1024 ** 3


class _Cluster:
    def __init__(self):
        self.partitions = ["gpu", "kempner", "kempner_h100"]
        self.runs = []
        self.failures = 0
        self.asked = []


@pytest.fixture
def cluster(monkeypatch):
    """sinfo and sacct answering from a table the test fills in."""
    state = _Cluster()

    def runs_ending_in(began, ended, partitions, timeout, report_failures=False):
        state.asked.append((began, ended, tuple(partitions)))
        found = [r for r in state.runs if began <= r.end <= ended]
        return (found, state.failures) if report_failures else found

    monkeypatch.setattr(collect, "known_partitions", lambda timeout: list(state.partitions))
    monkeypatch.setattr(collect, "runs_ending_in", runs_ending_in)
    return state


class _Endpoint:
    def __init__(self):
        self.refused = {}
        self.fetched = []


@pytest.fixture
def endpoint(monkeypatch):
    """A metrics endpoint that answers every run with an empty series unless told to refuse it."""
    state = _Endpoint()

    def fetch_run(client, record, specs, host_specs, timeout, step=None):
        state.fetched.append(int(record.jobid_raw))
        if int(record.jobid_raw) in state.refused:
            raise ScopeError(state.refused[int(record.jobid_raw)])
        return collect.RunData(job=collect.job_of(record), cards=[], nodes=[], fragments=[],
                               figures=[], step=60)

    monkeypatch.setattr(collect, "fetch_run", fetch_run)
    monkeypatch.setattr("sgpu.scope.prometheus.client_from_config",
                        lambda cfg, timeout: types.SimpleNamespace(sampling_period=60))
    return state


def _windows(shard):
    with closing(store.connect(str(shard), read_only=True)) as db, db:
        return db.execute("SELECT status, detail FROM scrape_windows").fetchall()


def _archived(shard):
    with closing(store.connect(str(shard), read_only=True)) as db, db:
        return sorted(r[0] for r in db.execute("SELECT jobid_raw FROM archived_jobs"))


def _collected_at(shard, stamp):
    with closing(store.connect(str(shard))) as db, db:
        store.pin_grid(db, 7200, 60, "")
        store.mark_window(db, cluster="", window_start=AUGUST, window_seconds=7200, step=60,
                          metrics=["smact"], partitions=["kempner"], status="complete",
                          counters={}, presence="bare")
        db.execute("UPDATE scrape_windows SET collected_at = ?", (stamp,))
        db.commit()


def _hours_ago(hours):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(int(time.time()) - hours * 3600))


def _auto_line(out):
    return next(line for line in out.splitlines() if "--since auto ->" in line)


def test_configured_partitions_that_match_nothing_on_this_cluster_are_refused(
        tmp_path, cluster, capsys):
    cluster.partitions = ["gpu", "shared"]
    code = cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08", "--dry-run"])
    assert code == 1
    assert "none of kempner* matches a partition on this cluster" in capsys.readouterr().err
    assert cluster.asked == [], "sacct was asked about partitions that do not exist"


def test_the_partitions_asked_for_are_the_configured_patterns_expanded_on_this_cluster(
        tmp_path, cluster, capsys):
    assert cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08", "--dry-run"]) == 0
    assert cluster.asked and cluster.asked[0][2] == ("kempner", "kempner_h100")


def test_a_slice_past_the_end_of_the_month_is_nothing_to_do(tmp_path, cluster, capsys):
    code = cli.main(["collect", "--store", str(tmp_path), "--month", "2026-02", "--slice", "5",
                     "--dry-run"])
    assert code == 0
    assert "2026-02 has fewer than 5 slice(s); nothing to do" in capsys.readouterr().out
    assert cluster.asked == []


def test_a_slice_covers_only_the_runs_that_ended_inside_it(tmp_path, cluster, capsys):
    cluster.runs = [_Run(1, AUGUST, AUGUST + 86400), _Run(2, AUGUST + 8 * 86400,
                                                          AUGUST + 9 * 86400)]
    code = cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08", "--slice", "2",
                     "--dry-run"])
    out = capsys.readouterr().out
    assert code == 0
    assert "1 run(s) ended in 2026-08-08T00:00:01Z .. 2026-08-15T00:00:01Z" in out, out
    assert "series-2026-08.sqlite3" in out


def test_a_dry_run_says_how_many_sacct_slices_could_not_be_enumerated(tmp_path, cluster, capsys):
    cluster.runs = [_Run(1, AUGUST, AUGUST + 3600)]
    cluster.failures = 2
    assert cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08",
                     "--dry-run"]) == 0
    assert "2 sacct slice(s) failed and were not enumerated" in capsys.readouterr().out


def test_a_run_the_endpoint_refuses_fails_the_collect_and_leaves_the_window_partial(
        tmp_path, cluster, endpoint, capsys):
    cluster.runs = [_Run(41, AUGUST, AUGUST + 3600), _Run(42, AUGUST, AUGUST + 7200)]
    endpoint.refused[42] = "query timed out after 30s"
    code = cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08"])
    out = capsys.readouterr().out
    shard = tmp_path / "series-2026-08.sqlite3"
    assert code == 1
    assert "1 run(s) stored, 0 skipped, 0 without samples, 1 failed" in out, out
    assert _archived(shard) == [41]
    assert _windows(shard) == [("partial", "query timed out after 30s")]


def test_a_collect_whose_series_holds_both_infinities_stores_the_rest_and_finishes(
        tmp_path, cluster, endpoint, monkeypatch, capsys):
    cluster.runs = [_Run(41, AUGUST, AUGUST + 3600), _Run(42, AUGUST, AUGUST + 7200)]
    readings = [1.0, math.inf, -math.inf, 2.0]

    def fetch_run(client, record, specs, host_specs, timeout, step=None):
        first, step = collect.run_grid(record, step)
        samples = {"GPU-a": {first + i * step: {"SM": value}
                             for i, value in enumerate(readings)}}
        return collect.RunData(
            job=collect.job_of(record),
            cards=[store.Card(jobid_raw=record.jobid_raw, run_start=record.start,
                              uuid="GPU-a", node="n1", minor="0")],
            nodes=[], figures=[], step=step,
            fragments=collect.fragments_from_series(samples, "gpu", record.jobid_raw,
                                                    record.start, first, step, record.end,
                                                    {"SM": "smact"}))

    monkeypatch.setattr(collect, "fetch_run", fetch_run)
    code = cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08"])
    out = capsys.readouterr().out
    shard = tmp_path / "series-2026-08.sqlite3"
    assert code == 0, out
    assert "2 run(s) stored, 0 skipped, 0 without samples, 0 failed" in out, out
    assert [status for status, _detail in _windows(shard)] == ["complete"]
    with closing(store.connect(str(shard), read_only=True)) as db, db:
        rows = db.execute("SELECT jobid_raw, arrived, sum, min, max, encoding, series, "
                          "expected FROM gpu_scrapes ORDER BY jobid_raw").fetchall()
    assert [row[:5] for row in rows] == [(41, 2, 3.0, 1.0, 2.0), (42, 2, 3.0, 1.0, 2.0)]
    held = store.decode(rows[0][5], rows[0][6], rows[0][7])
    assert held[0] == 1.0 and held[3] == 2.0
    assert math.isnan(held[1]) and math.isnan(held[2]), "an infinity was stored as a reading"


def _failing_write(monkeypatch, failing_jobid, error):
    real = store.write_run

    def write_run(db, job, **kw):
        if job.jobid_raw == failing_jobid:
            with db:
                raise error
        real(db, job=job, **kw)

    monkeypatch.setattr(store, "write_run", write_run)
    return real


def test_a_run_that_fails_in_an_unexpected_way_fails_alone_and_stays_due(
        tmp_path, cluster, endpoint, monkeypatch, capsys):
    cluster.runs = [_Run(41, AUGUST, AUGUST + 3600), _Run(42, AUGUST, AUGUST + 7200)]
    real = _failing_write(monkeypatch, 41, ValueError("-inf + inf in fsum"))
    code = cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08"])
    out = capsys.readouterr()
    shard = tmp_path / "series-2026-08.sqlite3"
    assert code == 1
    assert "1 run(s) stored, 0 skipped, 0 without samples, 1 failed" in out.out, out.out
    why = ("job 41 not collected: ValueError: -inf + inf in fsum. It stays due, so the next "
           "collect asks again")
    assert why in out.err
    assert _archived(shard) == [42]
    assert _windows(shard) == [("partial", why)]
    with closing(store.connect(str(shard), read_only=True)) as db, db:
        assert store.grid_of(db) is not None, "the failed run rolled back the shard's grid"
    monkeypatch.setattr(store, "write_run", real)
    assert cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08"]) == 0
    assert _archived(shard) == [41, 42]


def test_a_shard_that_cannot_be_written_still_stops_the_collect(
        tmp_path, cluster, endpoint, monkeypatch, capsys):
    cluster.runs = [_Run(41, AUGUST, AUGUST + 3600), _Run(42, AUGUST, AUGUST + 7200)]
    _failing_write(monkeypatch, 41, sqlite3.OperationalError("database or disk is full"))
    with pytest.raises(sqlite3.OperationalError):
        cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08"])
    assert endpoint.fetched == [41], "a fault of the shard was retried for every run"


def test_a_mode_that_is_not_a_permission_mode_stops_collect_before_slurm_or_a_shard(
        tmp_path, cluster, endpoint, site_partitions, monkeypatch, capsys):
    site_partitions.write_text('[store]\npartitions = ["kempner*"]\nmode = "0880"\n')
    cluster.runs = [_Run(41, AUGUST, AUGUST + 3600)]
    listed = []
    monkeypatch.setattr(collect, "known_partitions",
                        lambda timeout: listed.append(timeout) or list(cluster.partitions))
    archive = tmp_path / "archive"
    archive.mkdir()
    code = cli.main(["collect", "--store", str(archive), "--month", "2026-08"])
    assert code == 2
    assert ('[store] mode must be an octal file mode from "0000" to "0777", such as "0640", '
            "not '0880'") in capsys.readouterr().err
    assert listed == [] and cluster.asked == [] and endpoint.fetched == []
    assert list(archive.iterdir()) == []


def test_a_later_round_retries_only_the_refused_run_and_completes_the_window(
        tmp_path, cluster, endpoint, capsys):
    cluster.runs = [_Run(41, AUGUST, AUGUST + 3600), _Run(42, AUGUST, AUGUST + 7200)]
    endpoint.refused[42] = "query timed out after 30s"
    assert cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08"]) == 1
    endpoint.refused.clear()
    capsys.readouterr()

    assert cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08"]) == 0
    shard = tmp_path / "series-2026-08.sqlite3"
    assert endpoint.fetched == [41, 42, 42], "a run already stored was fetched again"
    assert _archived(shard) == [41, 42]
    assert [status for status, _detail in _windows(shard)] == ["complete"]


def test_a_long_collect_reports_its_progress_every_hundred_runs(tmp_path, cluster, endpoint,
                                                                capsys):
    cluster.runs = [_Run(i, AUGUST, AUGUST + 3600) for i in range(1, 101)]
    assert cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08"]) == 0
    out = capsys.readouterr().out
    assert "series-2026-08.sqlite3  100/100 stored, 0 skipped" in out, out
    assert out.count("/100 stored") == 1


def test_a_stop_on_for_marks_its_shard_partial_and_leaves_later_shards_untouched(
        tmp_path, cluster, endpoint, monkeypatch, capsys):
    cluster.runs = [_Run(1, JULY, JULY + 3600), _Run(2, AUGUST, AUGUST + 3600)]
    ticks = []

    def clock():
        ticks.append(None)
        return 0.0 if len(ticks) == 1 else 1e9

    monkeypatch.setattr(cli.time, "monotonic", clock)
    code = cli.main(["collect", "--store", str(tmp_path), "--since", "400d", "--for", "1m"])
    out = capsys.readouterr().out
    assert code == cli.STOPPED_EARLY
    assert out.count("stopping on --for") == 1
    assert "2 NOT REACHED" in out, out
    assert [s for s, _d in _windows(tmp_path / "series-2026-07.sqlite3")] == ["partial"]
    assert not (tmp_path / "series-2026-08.sqlite3").exists(), "a later shard was opened"
    assert endpoint.fetched == []


def test_a_stop_on_for_after_a_failed_sacct_slice_exits_1(tmp_path, cluster, endpoint,
                                                          monkeypatch, capsys):
    cluster.runs = [_Run(1, JULY, JULY + 3600)]
    cluster.failures = 1
    ticks = []

    def clock():
        ticks.append(None)
        return 0.0 if len(ticks) == 1 else 1e9

    monkeypatch.setattr(cli.time, "monotonic", clock)
    code = cli.main(["collect", "--store", str(tmp_path), "--since", "400d", "--for", "1m"])
    assert code == 1
    assert "stopping on --for" in capsys.readouterr().out


def _in_windows(*windows):
    """One run ending in each of these 2-hour windows of August, two in a window named twice."""
    runs, seen = [], {}
    for raw, window in enumerate(windows, start=1):
        seen[window] = seen.get(window, 0) + 1
        end = AUGUST + window * 7200 + 600 * seen[window]
        runs.append(_Run(raw, end - 300, end))
    return runs


def test_a_budget_stops_after_that_many_windows_and_the_next_round_goes_on(
        tmp_path, cluster, endpoint, capsys):
    cluster.runs = _in_windows(0, 1, 1, 3)
    argv = ["collect", "--store", str(tmp_path), "--month", "2026-08", "--budget", "2"]
    assert cli.main(argv) == cli.STOPPED_EARLY
    out = capsys.readouterr().out
    assert "stopping on --budget after 2 window(s)" in out, out
    assert "1 NOT REACHED" in out
    assert endpoint.fetched == [1, 2, 3], "the budget did not stop the collect"
    shard = tmp_path / "series-2026-08.sqlite3"
    assert [status for status, _detail in _windows(shard)] == ["partial"]

    assert cli.main(argv) == 0, "windows already collected were charged to the budget"
    assert endpoint.fetched == [1, 2, 3, 4]
    assert [status for status, _detail in _windows(shard)] == ["complete"]


def test_a_budget_as_wide_as_the_work_finishes_it(tmp_path, cluster, endpoint, capsys):
    cluster.runs = _in_windows(0, 1, 1, 3)
    assert cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08",
                     "--budget", "3"]) == 0
    assert endpoint.fetched == [1, 2, 3, 4]
    assert "NOT REACHED" not in capsys.readouterr().out


def test_a_budget_below_one_window_is_refused(tmp_path, cluster, capsys):
    assert cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08",
                     "--budget", "0"]) == 2
    assert "--budget is a number of windows, at least 1 (got 0)" in capsys.readouterr().err
    assert cluster.asked == [], "sacct was asked before the budget was checked"


def test_a_zero_window_is_refused_before_the_lock_any_slurm_query_or_any_file(
        tmp_path, cluster, monkeypatch, capsys):
    config = tmp_path / "store.toml"
    config.write_text('[store]\npartitions = ["kempner*"]\nwindow = "0s"\n')
    monkeypatch.setenv("SGPU_STORE_CONFIG", str(config))
    listed = []
    monkeypatch.setattr(collect, "known_partitions",
                        lambda timeout: listed.append(timeout) or list(cluster.partitions))
    cluster.runs = [_Run(1, AUGUST, AUGUST + 3600)]
    archive = tmp_path / "archive"
    assert cli.main(["collect", "--store", str(archive), "--month", "2026-08"]) == 2
    assert "[store] window must be a duration above 0" in capsys.readouterr().err
    assert cluster.asked == [] and listed == []
    assert not archive.exists(), "the lock or a shard was written before the refusal"


@pytest.mark.parametrize("flags, said", [
    (["--month", "2026-08", "--slice", "0"], "--slice is 1-based, at least 1 (got 0)"),
    (["--month", "2026-08", "--slice", "-1"], "--slice is 1-based, at least 1 (got -1)"),
    (["--for", "0s"], "--for must be a duration above 0 (got 0s)"),
    (["--for", "soon"], "invalid duration 'soon'"),
    (["--since", "four hours"], "invalid duration 'four hours'"),
])
def test_a_collect_flag_out_of_range_is_refused_before_the_lock(tmp_path, cluster, capsys,
                                                               flags, said):
    archive = tmp_path / "archive"
    assert cli.main(["collect", "--store", str(archive)] + flags) == 2
    assert said in capsys.readouterr().err
    assert cluster.asked == [] and not archive.exists()


@pytest.mark.parametrize("command", [["collect", "--month", "2026-08"],
                                     ["refresh-identity", "--month", "2026-08"]])
@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "-5"])
def test_an_sacct_timeout_that_is_negative_or_not_finite_is_refused_first(
        tmp_path, cluster, capsys, command, value):
    archive = tmp_path / "archive"
    assert cli.main(command + ["--store", str(archive), "--sacct-timeout=%s" % value]) == 2
    assert "--sacct-timeout must be a finite number of seconds, 0 or more" in (
        capsys.readouterr().err)
    assert cluster.asked == [] and not archive.exists()


def test_a_dry_run_into_an_archive_not_made_yet_creates_nothing(tmp_path, cluster, capsys):
    cluster.runs = [_Run(1, AUGUST, AUGUST + 3600)]
    target = tmp_path / "new-arch"
    assert cli.main(["collect", "--store", str(target), "--month", "2026-08", "--dry-run"]) == 0
    assert "series-2026-08.sqlite3" in capsys.readouterr().out
    assert not target.exists(), "a dry run created the archive directory"


def test_a_dry_run_of_the_per_user_archive_creates_nothing(cluster, capsys):
    cluster.runs = [_Run(1, AUGUST, AUGUST + 3600)]
    assert cli.main(["collect", "--month", "2026-08", "--dry-run"]) == 0
    assert not os.path.exists(cli.settings.default_store_path()), (
        "a dry run created the per-user archive")


def test_a_dry_run_of_a_part_in_a_directory_not_made_yet_creates_nothing(
        tmp_path, cluster, capsys):
    cluster.runs = [_Run(1, AUGUST, AUGUST + 3600)]
    part = tmp_path / "backfill" / "parts" / "01-2026-08-1.sqlite3"
    assert cli.main(["collect", "--month", "2026-08", "--out", str(part), "--dry-run"]) == 0
    assert not (tmp_path / "backfill").exists(), "a dry run created the parts directory"


def test_the_first_real_collect_makes_the_per_user_archive_and_its_parents(
        cluster, endpoint, capsys):
    cluster.runs = [_Run(1, AUGUST, AUGUST + 3600)]
    assert cli.main(["collect", "--month", "2026-08"]) == 0
    assert os.path.exists(os.path.join(cli.settings.default_store_path(),
                                       "series-2026-08.sqlite3"))


def test_a_real_collect_of_a_part_makes_its_directory(tmp_path, cluster, endpoint, capsys):
    cluster.runs = [_Run(1, AUGUST, AUGUST + 3600)]
    part = tmp_path / "backfill" / "parts" / "01-2026-08-1.sqlite3"
    assert cli.main(["collect", "--month", "2026-08", "--out", str(part)]) == 0
    assert part.exists()


def test_the_dry_run_help_says_what_a_preview_still_asks(capsys):
    with pytest.raises(SystemExit):
        cli.main(["collect", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "query nothing" not in text
    assert ("It still asks sinfo and sacct, but fetches nothing from Prometheus, takes no "
            "lock, and creates and writes nothing") in text


def test_the_for_help_says_the_deadline_is_checked_before_each_run(capsys):
    with pytest.raises(SystemExit):
        cli.main(["collect", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "the last window is finished" not in text
    said = ("The deadline is checked before each run, so a run in progress is never cut off; "
            "the runs not reached stay due, the window is recorded as partial, and the "
            "collect exits %d (1 when a run or an sacct slice failed)" % cli.STOPPED_EARLY)
    assert said in text, text


def test_a_run_is_due_settle_after_it_ends_before_its_window_closes(
        tmp_path, cluster, endpoint, monkeypatch, capsys):
    """[store] settle (20m) counts from the run's end and from now; the 2h grid holds none back."""
    opened = AUGUST + 10 * 7200
    cluster.runs = [_Run(1, opened, opened + 300), _Run(2, opened, opened + 900)]
    monkeypatch.setattr(cli.time, "time", lambda: opened + 1800)
    assert cli.main(["collect", "--store", str(tmp_path), "--since", "4h"]) == 0
    assert endpoint.fetched == [1]
    assert cluster.asked[0][1] == opened + 600


def test_the_docs_say_settle_counts_from_a_run_end_and_frequency_buys_freshness():
    root = pathlib.Path(__file__).resolve().parents[2]
    reference = " ".join((root / "docs" / "configuration.md").read_text().split())
    deployment = " ".join((root / "docs" / "deployment.md").read_text().split())
    settle = reference.split("- `settle`: duration", 1)[1].split("- `max_rows`", 1)[0]
    assert "How long after a run ends to wait" in settle
    assert "a run can be collected before its window closes" in settle
    assert "cannot make the data fresher" not in deployment
    assert "Collecting more often makes the data fresher" in deployment
    assert "`sgpu store collect --for` checks the deadline before each run" in deployment
    assert "collect exits 75 (1 when a run or an sacct slice failed)" in deployment


def test_an_archive_that_cannot_be_written_is_refused_with_a_way_to_build_your_own(
        tmp_path, cluster, capsys):
    target = tmp_path / "missing" / "arch"
    code = cli.main(["collect", "--store", str(target), "--month", "2026-08"])
    err = capsys.readouterr().err
    assert code == 1
    assert "cannot write %s: the directory %s does not exist" % (target, tmp_path / "missing") \
        in err, err
    assert "collect --store %s" % cli.settings.default_store_path() in err
    assert cluster.asked == []
    assert not target.exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="file permissions do not bind root")
def test_a_per_user_archive_that_cannot_be_written_does_not_point_at_itself(cluster, capsys):
    default = cli.settings.default_store_path()
    os.makedirs(default)
    os.chmod(default, 0o555)
    try:
        code = cli.main(["collect", "--month", "2026-08", "--dry-run"])
    finally:
        os.chmod(default, 0o755)
    err = capsys.readouterr().err
    assert code == 1
    assert "cannot write %s" % default in err
    assert "To build your own" not in err


@pytest.mark.parametrize("flag,text", [("--since", "1e308d"), ("--since", "99999999999999999999d"),
                                       ("--for", "99999999999999999999d"),
                                       ("--for", "9" * 400 + "s")], ids=lambda value: value[:24])
def test_a_duration_too_long_to_hold_is_refused_before_anything_runs(tmp_path, capsys, flag,
                                                                     text):
    assert cli.main(["collect", "--store", str(tmp_path), flag, text, "--dry-run"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("sgpu store: error: invalid duration %r" % text), err[:300]
    assert "Traceback" not in err


def test_auto_reads_past_a_shard_that_has_never_recorded_a_collect(tmp_path, cluster, capsys):
    _collected_at(tmp_path / "series-2026-08.sqlite3", _hours_ago(30))
    with closing(store.connect(str(tmp_path / "series-2026-09.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, 60, "")
    assert cli.main(["collect", "--store", str(tmp_path), "--since", "auto", "--dry-run"]) == 0
    assert "last collect 30.0h ago" in _auto_line(capsys.readouterr().out)


def test_auto_treats_a_shard_it_cannot_read_as_never_collected(tmp_path, cluster, capsys):
    (tmp_path / "series-2026-08.sqlite3").write_bytes(b"this is not a database" * 64)
    assert cli.main(["collect", "--store", str(tmp_path), "--since", "auto", "--dry-run"]) == 0
    assert "nothing collected here yet" in _auto_line(capsys.readouterr().out)


def test_auto_treats_a_collect_stamp_it_cannot_read_as_never_collected(tmp_path, cluster,
                                                                      capsys):
    _collected_at(tmp_path / "series-2026-08.sqlite3", "yesterday")
    assert cli.main(["collect", "--store", str(tmp_path), "--since", "auto", "--dry-run"]) == 0
    assert "nothing collected here yet" in _auto_line(capsys.readouterr().out)


@pytest.mark.parametrize("spelling", [0, 1], ids=["full-width", "arabic-indic"])
def test_auto_treats_a_collect_stamp_in_digits_other_than_ascii_as_never_collected(
        tmp_path, cluster, capsys, spelling):
    _collected_at(tmp_path / "series-2026-08.sqlite3", year_spelled(_hours_ago(30))[spelling])
    assert cli.main(["collect", "--store", str(tmp_path), "--since", "auto", "--dry-run"]) == 0
    assert "nothing collected here yet" in _auto_line(capsys.readouterr().out)


_CARD = {"UUID": "GPU-a", "host": "n1", "gpu": "0", "modelName": "NVIDIA H200"}


class _Answer:
    def __init__(self, result, path="/api/v1/query"):
        self.result = result
        self.kind = "matrix" if path.endswith("query_range") else "vector"

    def json(self):
        return {"status": "success", "data": {"resultType": self.kind, "result": self.result}}


def _answer(path, params):
    """One card for every run, sampled at whatever step a range query asks for."""
    if path.endswith("query_range"):
        stamps = range(int(params["start"]), int(params["end"]) + 1, int(params["step"]))
        return _Answer([{"metric": dict(_CARD), "values": [[t, "50"] for t in stamps]}], path)
    if "timestamp(" in params["query"]:
        return _Answer([{"metric": dict(_CARD), "value": [params["time"], str(params["time"])]}])
    return _Answer([])


class _Prometheus(PrometheusClient):
    """An endpoint that refuses connections until it is up, then answers as _answer does."""

    def __init__(self):
        super().__init__("http://prometheus.invalid", 60, 5)
        self.up = False
        self.steps = []

    def _get(self, path, params, timeout):
        if not self.up:
            raise ConnectionRefusedError("connection refused")
        if path.endswith("query_range"):
            self.steps.append(int(params["step"]))
        return _answer(path, params)


def _answer_with_host(unknown):
    """_answer, with a host summary for n1 whose CPU count and memory allocation Prometheus
    answers as ``unknown``, and every other instant query answered for the card."""
    fields = {"cgroup_cpus": unknown, "cgroup_memory_total_bytes": unknown,
              "cgroup_cpu_total_seconds": "3600", "cgroup_memory_rss_bytes": "1000000000"}

    def answer(path, params):
        query = params.get("query", "")
        if path.endswith("query_range") or "timestamp(" in query:
            return _answer(path, params)
        for name, value in fields.items():
            if "(%s{" % name in query:
                return _Answer([{"metric": {"host": "n1", "jobid": "42"},
                                 "value": [params["time"], value]}])
        return _Answer([{"metric": dict(_CARD), "value": [params["time"], "50"]}])

    return answer


def _record(raw, start, end):
    return JobRecord(jobid=str(raw), state="COMPLETED", name="train", runtime="", nodes="1",
                     gpus=1, stats={}, start=start, end=end, duration=end - start,
                     jobid_raw=str(raw), cluster="", user="alice", account="kempner_lab",
                     partition="kempner")


def _series_rows(shard, raw):
    with closing(store.connect(str(shard), read_only=True)) as db, db:
        return db.execute("SELECT COUNT(*) FROM gpu_scrapes WHERE jobid_raw = ?",
                          (raw,)).fetchone()[0]


def test_an_outage_leaves_the_run_due_and_the_round_after_recovery_archives_it(
        tmp_path, cluster, monkeypatch, capsys):
    endpoint = _Prometheus()
    monkeypatch.setattr("sgpu.scope.prometheus.client_from_config",
                        lambda cfg, timeout: endpoint)
    cluster.runs = [_record(42, AUGUST, AUGUST + 7200)]
    shard = tmp_path / "series-2026-08.sqlite3"

    assert cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08"]) == 1
    said = capsys.readouterr()
    assert "0 without samples, 1 failed" in said.out, said.out
    assert "job 42 not collected" in said.err, said.err
    assert "ConnectionRefusedError: connection refused" in said.err
    assert _archived(shard) == [], "the outage was archived as a run without samples"
    [(status, detail)] = _windows(shard)
    assert status == "partial" and "connection refused" in detail

    endpoint.up = True
    assert cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08"]) == 0
    assert "1 run(s) stored, 0 skipped, 0 without samples, 0 failed" in capsys.readouterr().out
    assert _archived(shard) == [42]
    assert _series_rows(shard, 42) > 0, "the recovered run was archived without its series"
    assert [status for status, _detail in _windows(shard)] == ["complete"]


def test_a_run_prometheus_answers_without_samples_is_recorded_and_not_asked_again(
        tmp_path, cluster, monkeypatch, capsys):
    endpoint = _Prometheus()
    endpoint.up = True
    monkeypatch.setattr(endpoint, "_get", lambda path, params, timeout: _Answer([], path))
    monkeypatch.setattr("sgpu.scope.prometheus.client_from_config",
                        lambda cfg, timeout: endpoint)
    cluster.runs = [_record(42, AUGUST, AUGUST + 7200)]
    assert cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08"]) == 0
    assert "1 without samples, 0 failed" in capsys.readouterr().out
    assert _archived(tmp_path / "series-2026-08.sqlite3") == [42]
    assert cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08"]) == 0
    assert "0 run(s) stored, 1 skipped" in capsys.readouterr().out


EARLIER = "2026-08-02T00:00:00Z"


def _stored_earlier(shard, raw=42, start=AUGUST, end=AUGUST + 7200):
    """A shard holding run ``raw`` with a card, a node, a series and a figure, collected at
    EARLIER under no list, so a collect that asks for more than smact collects it again."""
    with closing(store.connect(str(shard))) as db, db:
        store.pin_grid(db, 7200, 60, "")
        store.write_run(
            db, cluster="", step=60, job=collect.job_of(_record(raw, start, end)),
            cards=[store.Card(raw, start, "GPU-old", "n0", "0")],
            nodes=[store.NodeAlloc(raw, start, "n0", 4, 512)],
            fragments=[store.Fragment(raw, start, "gpu", "GPU-old", "smact", start,
                                      [90.0, 90.0])],
            figures=[store.Figure("job", "", "smact", 90.0)])
        db.execute("UPDATE archived_jobs SET collected_at = ?, series_at = ?", (EARLIER, EARLIER))


def _run_rows(shard, raw=42):
    with closing(store.connect(str(shard), read_only=True)) as db, db:
        return {table: db.execute("SELECT COUNT(*) FROM %s WHERE jobid_raw = ?" % table,
                                  (raw,)).fetchone()[0]
                for table in ("archived_gpus", "archived_nodes", "gpu_scrapes", "job_metrics")}


def _job_column(shard, column, raw=42):
    with closing(store.connect(str(shard), read_only=True)) as db, db:
        return db.execute("SELECT %s FROM archived_jobs WHERE jobid_raw = ?" % column,
                          (raw,)).fetchone()[0]


def _without_samples(monkeypatch, held):
    """An endpoint with no GPU samples for any run, whose join has a sample at a run's start
    when ``held``, and which refuses that question when ``held`` is None. The questions asked
    are returned."""
    endpoint = _Prometheus()
    endpoint.up = True
    asked = []

    def answer(path, params, timeout):
        query = params.get("query", "")
        if query.startswith("count("):
            asked.append((query, params["time"]))
            if held is None:
                raise ConnectionRefusedError("connection refused")
            return _Answer([{"metric": {}, "value": [params["time"], "8"]}] if held else [])
        return _Answer([], path)

    monkeypatch.setattr(endpoint, "_get", answer)
    monkeypatch.setattr("sgpu.scope.prometheus.client_from_config",
                        lambda cfg, timeout: endpoint)
    return asked


def test_a_run_prometheus_still_holds_but_answers_without_samples_loses_its_stored_samples(
        tmp_path, cluster, monkeypatch, capsys):
    shard = tmp_path / "series-2026-08.sqlite3"
    _stored_earlier(shard)
    asked = _without_samples(monkeypatch, held=True)
    cluster.runs = [_record(42, AUGUST, AUGUST + 7200)]
    assert cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08"]) == 0
    out = capsys.readouterr().out
    assert set(_run_rows(shard).values()) == {0}, "the archive still serves the replaced samples"
    assert _job_column(shard, "series_at") not in ("", EARLIER)
    assert ("job 42: Prometheus still holds the run and answered no GPU samples; deleted the "
            "samples stored at %s" % EARLIER) in out, out
    assert "1 run(s) without samples replaced the samples stored earlier" in out, out
    assert asked == [("count(%s{})" % jconfig.gpu_join(), AUGUST)]
    assert _job_column(shard, "expired_at") == ""


def test_a_run_prometheus_no_longer_holds_keeps_its_stored_samples_and_their_time(
        tmp_path, cluster, monkeypatch, capsys):
    shard = tmp_path / "series-2026-08.sqlite3"
    _stored_earlier(shard)
    before = _run_rows(shard)
    _without_samples(monkeypatch, held=False)
    cluster.runs = [_record(42, AUGUST, AUGUST + 7200)]
    assert cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08"]) == 0
    out = capsys.readouterr().out
    assert _run_rows(shard) == before
    assert _job_column(shard, "series_at") == EARLIER, (
        "the kept samples were credited to a collection that found none")
    assert ("job 42: Prometheus answered no GPU samples and no longer holds the run; kept the "
            "samples stored at %s" % EARLIER) in out, out
    assert "0 without samples, 0 failed; 1 run(s) kept the samples stored earlier" in out, out
    assert [status for status, _detail in _windows(shard)] == ["complete"]
    assert _job_column(shard, "expired_at") not in ("", EARLIER)
    with closing(store.connect(str(shard), read_only=True)) as db, db:
        assert db.execute("SELECT runs_kept FROM scrape_windows").fetchone()[0] == 1


def test_a_run_whose_retention_check_fails_stays_due_and_keeps_its_stored_samples(
        tmp_path, cluster, monkeypatch, capsys):
    shard = tmp_path / "series-2026-08.sqlite3"
    _stored_earlier(shard)
    before = _run_rows(shard)
    _without_samples(monkeypatch, held=None)
    cluster.runs = [_record(42, AUGUST, AUGUST + 7200)]
    assert cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08"]) == 1
    said = capsys.readouterr()
    assert "asking whether Prometheus still holds the run failed" in said.err, said.err
    assert _run_rows(shard) == before and _job_column(shard, "series_at") == EARLIER
    assert [status for status, _detail in _windows(shard)] == ["partial"]


@pytest.mark.parametrize("result", [{}, "up", [{"value": [1, "2"]}]],
                         ids=["object", "string", "series-without-labels"])
def test_a_malformed_answer_leaves_the_run_due_rather_than_recorded_without_samples(
        tmp_path, cluster, monkeypatch, capsys, result):
    endpoint = _Prometheus()
    endpoint.up = True
    monkeypatch.setattr(endpoint, "_get", lambda path, params, timeout: _Answer(result, path))
    monkeypatch.setattr("sgpu.scope.prometheus.client_from_config",
                        lambda cfg, timeout: endpoint)
    cluster.runs = [_record(42, AUGUST, AUGUST + 7200)]
    shard = tmp_path / "series-2026-08.sqlite3"
    assert cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08"]) == 1
    said = capsys.readouterr()
    assert "0 without samples, 1 failed" in said.out, said.out
    assert "job 42 not collected" in said.err and "malformed answer: " in said.err, said.err
    assert _archived(shard) == [], "a malformed answer was archived as a run without samples"

    monkeypatch.setattr(endpoint, "_get", lambda path, params, timeout: _answer(path, params))
    assert cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08"]) == 0
    assert "1 run(s) stored, 0 skipped" in capsys.readouterr().out
    assert _archived(shard) == [42]


def test_a_hung_prometheus_costs_one_timeout_per_run_and_leaves_it_due(tmp_path, cluster,
                                                                       monkeypatch, capsys):
    endpoint = _Prometheus()
    endpoint.up = True
    asked = []

    def hung(path, params, timeout):
        asked.append(path)
        if path.endswith("query_range"):
            raise TimeoutError("timed out")
        return _answer(path, params)

    monkeypatch.setattr(endpoint, "_get", hung)
    monkeypatch.setattr("sgpu.scope.prometheus.client_from_config",
                        lambda cfg, timeout: endpoint)
    cluster.runs = [_record(42, AUGUST, AUGUST + 7200)]
    assert cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08"]) == 1
    assert "TimeoutError: timed out" in capsys.readouterr().err
    assert [path.endswith("query_range") for path in asked] == [False, True], (
        "the run asked Prometheus again after a query was lost")
    assert _archived(tmp_path / "series-2026-08.sqlite3") == []


def _steps(shard):
    """The step the shard pins, the steps its windows record and the steps its samples are on."""
    with closing(store.connect(str(shard), read_only=True)) as db, db:
        return (store.grid_of(db)[1],
                {row[0] for row in db.execute("SELECT step FROM scrape_windows")},
                {row[0] for row in db.execute("SELECT step FROM gpu_scrapes")})


def test_a_configured_store_step_is_the_step_queried_stored_and_pinned(
        tmp_path, cluster, monkeypatch, capsys):
    config = tmp_path / "store.toml"
    config.write_text('[store]\npartitions = ["kempner*"]\nstep = 120\n')
    monkeypatch.setenv("SGPU_STORE_CONFIG", str(config))
    endpoint = _Prometheus()
    endpoint.up = True
    monkeypatch.setattr("sgpu.scope.prometheus.client_from_config",
                        lambda cfg, timeout: endpoint)
    cluster.runs = [_record(42, AUGUST, AUGUST + 7200)]
    assert cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08"]) == 0
    assert endpoint.steps and set(endpoint.steps) == {120}, "queried at the scrape interval"
    assert _steps(tmp_path / "series-2026-08.sqlite3") == (120, {120}, {120})


def test_a_sampling_period_the_jobstats_config_gives_is_the_archives_step(
        tmp_path, cluster, monkeypatch, capsys):
    site = tmp_path / "jobstats"
    site.mkdir()
    (site / "config.py").write_text('PROM_SERVER = "http://prometheus.invalid"\n'
                                    "SAMPLING_PERIOD = 30\n")
    scope = tmp_path / "scope.toml"
    scope.write_text('[prometheus]\nsite_prom_config_path = "%s"\n' % site)
    monkeypatch.setenv("SGPU_SCOPE_CONFIG", str(scope))
    monkeypatch.setattr(jconfig, "_active", None)
    steps = []

    def answer(self, path, params, timeout):
        if path.endswith("query_range"):
            steps.append(int(params["step"]))
        return _answer(path, params)

    monkeypatch.setattr(PrometheusClient, "_get", answer)
    cluster.runs = [_record(42, AUGUST, AUGUST + 7200)]
    archive = tmp_path / "archive"
    archive.mkdir()
    assert cli.main(["collect", "--store", str(archive), "--month", "2026-08"]) == 0
    assert steps and set(steps) == {30}
    assert _steps(archive / "series-2026-08.sqlite3") == (30, {30}, {30}), (
        "the archive pins a step its samples are not on")


def test_an_archive_collected_at_the_jobstats_period_is_read_back_without_prometheus(
        tmp_path, cluster, monkeypatch):
    site = tmp_path / "jobstats"
    site.mkdir()
    (site / "config.py").write_text('PROM_SERVER = "http://prometheus.invalid"\n'
                                    "SAMPLING_PERIOD = 30\n")
    archive = tmp_path / "archive"
    archive.mkdir()
    scope = tmp_path / "scope.toml"
    scope.write_text('[prometheus]\nsite_prom_config_path = "%s"\n[store]\npath = ["%s"]\n'
                     % (site, archive))
    monkeypatch.setenv("SGPU_SCOPE_CONFIG", str(scope))
    monkeypatch.setattr(jconfig, "_active", None)
    monkeypatch.setattr(PrometheusClient, "_get",
                        lambda self, path, params, timeout: _answer(path, params))
    record = _record(42, AUGUST, AUGUST + 7200)
    cluster.runs = [record]
    assert cli.main(["collect", "--store", str(archive), "--month", "2026-08"]) == 0

    asked, drawn = _read_back(monkeypatch, record)
    assert asked == []
    assert [one.jobid for one in drawn] == ["42"]
    stamps = sorted(next(iter(drawn[0].gpu.values())))
    assert stamps[0] == AUGUST and stamps[-1] == AUGUST + 7200
    assert {b - a for a, b in zip(stamps, stamps[1:])} == {30}


def _read_back(monkeypatch, record, step=None, specs=None, host_specs=None):
    """A finished-job time series of ``record`` through scope, and the Prometheus queries asked.

    With ``host_specs`` it is the combined view, which reads host series too.
    """
    asked = []

    def no_prometheus(self, path, params, timeout):
        asked.append(params.get("query"))
        raise ConnectionRefusedError("the archive read asked Prometheus")

    monkeypatch.setattr(PrometheusClient, "_get", no_prometheus)
    monkeypatch.setattr(select, "select_jobs",
                        lambda selection, timeout: ([record.jobid], "job"))
    monkeypatch.setattr(select, "fetch", lambda jobids, timeout, **_kw: {record.jobid: record})
    drawn = []
    monkeypatch.setattr(select, "dcgm_timeseries",
                        lambda series, specs, options, out=None: drawn.extend(series))
    monkeypatch.setattr(select, "combined_timeseries",
                        lambda series, specs, options, out=None: drawn.extend(series))
    cfg = jconfig.get_config()
    assert cfg.sampling_period == 60 and not cfg.sampling_period_explicit
    options = (RenderOptions(view="all") if host_specs is None else
               RenderOptions(view="all", combined=True, cgroup_specs=host_specs))
    select.emit_timeseries(select.Request(mode=select.FINISHED, jobids=[record.jobid]), cfg,
                           5, 1, list(dcgm.catalog().default_specs) if specs is None else specs,
                           step, options)
    return asked, drawn


def _recorded_metrics(shard):
    db = store.connect(str(shard), read_only=True)
    try:
        return [row[0].split(",") for row in db.execute("SELECT metrics FROM scrape_windows")]
    finally:
        db.close()


def test_a_metric_left_out_of_the_collection_is_measured_live_not_read_as_absent(
        tmp_path, cluster, monkeypatch):
    archive = tmp_path / "archive"
    archive.mkdir()
    scope = tmp_path / "scope.toml"
    scope.write_text('[prometheus]\nurl = "http://prometheus.invalid"\n[store]\npath = ["%s"]\n'
                     '[metrics]\nextended = ["gpu"]\n' % archive)
    monkeypatch.setenv("SGPU_SCOPE_CONFIG", str(scope))
    monkeypatch.setattr(jconfig, "_active", None)
    monkeypatch.setattr(PrometheusClient, "_get",
                        lambda self, path, params, timeout: _answer(path, params))
    record = _record(42, AUGUST, AUGUST + 7200)
    cluster.runs = [record]
    assert cli.main(["collect", "--store", str(archive), "--month", "2026-08"]) == 0

    [recorded] = _recorded_metrics(archive / "series-2026-08.sqlite3")
    assert [name for name in recorded if name.startswith("gpu:")] == [
        "gpu:duty_dcgm", "gpu:mem", "gpu:memtot"], recorded
    assert "host:mem" in recorded and "host:cpu" in recorded
    assert "gpu:tensor" not in recorded and "tensor" not in recorded

    asked, _drawn = _read_back(monkeypatch, record)
    assert asked, "tensor was never collected, yet the archive answered for it as absent"
    asked, drawn = _read_back(monkeypatch, record, specs=[dcgm.spec_named("gpu")])
    assert asked == [], "a metric the collector asked for was not served from the archive"
    assert [one.jobid for one in drawn] == ["42"]


def test_a_host_metric_left_out_of_the_collection_is_measured_live_not_read_as_absent(
        tmp_path, cluster, monkeypatch):
    archive = tmp_path / "archive"
    archive.mkdir()
    scope = tmp_path / "scope.toml"
    scope.write_text('[prometheus]\nurl = "http://prometheus.invalid"\n[store]\npath = ["%s"]\n'
                     '[metrics]\nextended = ["gpu", "cpu"]\n' % archive)
    monkeypatch.setenv("SGPU_SCOPE_CONFIG", str(scope))
    monkeypatch.setattr(jconfig, "_active", None)
    monkeypatch.setattr(PrometheusClient, "_get",
                        lambda self, path, params, timeout: _answer(path, params))
    record = _record(42, AUGUST, AUGUST + 7200)
    cluster.runs = [record]
    assert cli.main(["collect", "--store", str(archive), "--month", "2026-08"]) == 0

    [recorded] = _recorded_metrics(archive / "series-2026-08.sqlite3")
    assert [name for name in recorded if name.startswith("host:")] == ["host:cpu"], recorded

    gpu = [dcgm.spec_named("gpu")]
    asked, _drawn = _read_back(monkeypatch, record, specs=gpu,
                               host_specs=[cpu.spec_named("cache")])
    assert asked, "cache was never collected, yet the archive answered for it as absent"
    asked, drawn = _read_back(monkeypatch, record, specs=gpu,
                              host_specs=[cpu.spec_named("cpu")])
    assert asked == [], "a host metric the collector asked for was not served from the archive"
    assert [one.jobid for one in drawn] == ["42"]


def _extended(tmp_path, monkeypatch, archive, names):
    """Point scope at ``archive``, with ``names`` as its [metrics] extended list."""
    scope = tmp_path / "scope.toml"
    scope.write_text('[prometheus]\nurl = "http://prometheus.invalid"\n[store]\npath = ["%s"]\n'
                     '[metrics]\nextended = [%s]\n'
                     % (archive, ", ".join('"%s"' % name for name in names)))
    monkeypatch.setenv("SGPU_SCOPE_CONFIG", str(scope))
    monkeypatch.setattr(jconfig, "_active", None)


def _prometheus(monkeypatch, up=True):
    def refused(self, path, params, timeout):
        raise ConnectionRefusedError("connection refused")

    monkeypatch.setattr(PrometheusClient, "_get",
                        (lambda self, path, params, timeout: _answer(path, params)) if up
                        else refused)


def _collect_august(archive):
    return cli.main(["collect", "--store", str(archive), "--month", "2026-08"])


def _added_later(tmp_path, cluster, monkeypatch, before, after):
    """A month collected with ``before``, then again with ``after`` while Prometheus is down."""
    archive = tmp_path / "archive"
    archive.mkdir()
    record = _record(42, AUGUST, AUGUST + 7200)
    cluster.runs = [record]
    _extended(tmp_path, monkeypatch, archive, before)
    _prometheus(monkeypatch)
    assert _collect_august(archive) == 0
    _extended(tmp_path, monkeypatch, archive, after)
    _prometheus(monkeypatch, up=False)
    return archive, record, _collect_august(archive)


def test_a_gpu_metric_added_later_is_measured_live_until_the_run_is_collected_again(
        tmp_path, cluster, monkeypatch, capsys):
    archive, record, again = _added_later(tmp_path, cluster, monkeypatch,
                                          ["gpu"], ["gpu", "tensor"])
    tensor = [dcgm.spec_named("tensor")]
    asked, _drawn = _read_back(monkeypatch, record, specs=tensor)
    assert asked, "tensor was never fetched for the run, yet the archive answered for it"
    assert again == 1, "the run was skipped instead of being collected again for tensor"
    asked, _drawn = _read_back(monkeypatch, record, specs=[dcgm.spec_named("gpu")])
    assert asked == [], "a metric the run was collected with stopped being served"

    _prometheus(monkeypatch)
    capsys.readouterr()
    assert _collect_august(archive) == 0
    assert "1 run(s) stored, 0 skipped" in capsys.readouterr().out
    asked, drawn = _read_back(monkeypatch, record, specs=tensor)
    assert asked == [], "the run collected again with tensor was not served from the archive"
    cells = next(iter(drawn[0].gpu.values()))
    assert any("TENSOR%" in values for values in cells.values())


def test_a_host_metric_added_later_is_measured_live_until_the_run_is_collected_again(
        tmp_path, cluster, monkeypatch, capsys):
    archive, record, again = _added_later(tmp_path, cluster, monkeypatch,
                                          ["gpu", "cpu"], ["gpu", "cpu", "cache"])
    gpu = [dcgm.spec_named("gpu")]
    asked, _drawn = _read_back(monkeypatch, record, specs=gpu,
                               host_specs=[cpu.spec_named("cache")])
    assert asked, "cache was never fetched for the run, yet the archive answered for it"
    assert again == 1, "the run was skipped instead of being collected again for cache"
    asked, _drawn = _read_back(monkeypatch, record, specs=gpu,
                               host_specs=[cpu.spec_named("cpu")])
    assert asked == [], "a host metric the run was collected with stopped being served"

    _prometheus(monkeypatch)
    capsys.readouterr()
    assert _collect_august(archive) == 0
    assert "1 run(s) stored, 0 skipped" in capsys.readouterr().out
    asked, _drawn = _read_back(monkeypatch, record, specs=gpu,
                               host_specs=[cpu.spec_named("cache")])
    assert asked == [], "the run collected again with cache was not served from the archive"


@pytest.mark.parametrize("unknown", ["NaN", "+Inf"])
def test_a_host_summary_answered_as_nan_or_infinity_is_stored_as_unknown(
        tmp_path, cluster, monkeypatch, unknown):
    archive = tmp_path / "archive"
    archive.mkdir()
    scope = tmp_path / "scope.toml"
    scope.write_text('[prometheus]\nurl = "http://prometheus.invalid"\n[store]\npath = ["%s"]\n'
                     % archive)
    monkeypatch.setenv("SGPU_SCOPE_CONFIG", str(scope))
    monkeypatch.setattr(jconfig, "_active", None)
    answer = _answer_with_host(unknown)
    monkeypatch.setattr(PrometheusClient, "_get",
                        lambda self, path, params, timeout: answer(path, params))
    cluster.runs = [_record(42, AUGUST, AUGUST + 7200)]
    assert cli.main(["collect", "--store", str(archive), "--month", "2026-08"]) == 0

    with closing(store.connect(str(archive / "series-2026-08.sqlite3"), read_only=True)) as db, db:
        assert db.execute("SELECT jobid_raw FROM archived_jobs").fetchall() == [(42,)]
        assert db.execute("SELECT node, cpus, total_memory FROM archived_nodes").fetchall() == [
            ("n1", 0, 0)]
        host = dict(db.execute("SELECT metric, value FROM job_metrics WHERE level = 'host'"))
        figured = db.execute("SELECT COUNT(*) FROM job_metrics WHERE level != 'host' "
                             "AND value IS NOT NULL").fetchone()[0]
    assert host == {"cpus": None, "total_memory": None, "total_time": 3600.0,
                    "used_memory": 1e9}
    assert figured > 0


def test_an_archive_collected_at_a_configured_store_step_is_read_back_at_that_step(
        tmp_path, cluster, monkeypatch):
    archive = tmp_path / "archive"
    archive.mkdir()
    settings_file = tmp_path / "store.toml"
    settings_file.write_text('[store]\npartitions = ["kempner*"]\nstep = 120\n')
    monkeypatch.setenv("SGPU_STORE_CONFIG", str(settings_file))
    scope = tmp_path / "scope.toml"
    scope.write_text('[prometheus]\nurl = "http://prometheus.invalid"\n[store]\npath = ["%s"]\n'
                     % archive)
    monkeypatch.setenv("SGPU_SCOPE_CONFIG", str(scope))
    monkeypatch.setattr(jconfig, "_active", None)
    monkeypatch.setattr(PrometheusClient, "_get",
                        lambda self, path, params, timeout: _answer(path, params))
    record = _record(42, AUGUST, AUGUST + 7200)
    cluster.runs = [record]
    assert cli.main(["collect", "--store", str(archive), "--month", "2026-08"]) == 0
    monkeypatch.delenv("SGPU_STORE_CONFIG")

    asked, drawn = _read_back(monkeypatch, record)
    assert asked == []
    assert [one.jobid for one in drawn] == ["42"]
    stamps = sorted(next(iter(drawn[0].gpu.values())))
    assert stamps[0] == AUGUST and stamps[-1] == AUGUST + 7200
    assert {b - a for a, b in zip(stamps, stamps[1:])} == {120}

    asked, _drawn = _read_back(monkeypatch, record, step=60)
    assert asked, "an explicit --step the archive does not hold was served from it"


def _window_at(shard, start, status, ago, until=None, partitions=("kempner",),
               metrics=("smact",)):
    covered = None if until is None else (start, _seconds_ago(until))
    with closing(store.connect(str(shard))) as db, db:
        store.pin_grid(db, 7200, 60, "")
        store.mark_window(db, cluster="", window_start=start, window_seconds=7200, step=60,
                          metrics=list(metrics), partitions=list(partitions), status=status,
                          counters={}, presence="bare", covered=covered)
        db.execute("UPDATE scrape_windows SET collected_at = ? WHERE window_start = ?",
                   (_hours_ago(ago), start))
        db.commit()


def _seconds_ago(hours):
    return int(time.time()) - int(hours * 3600)


def _aligned_hours_ago(hours):
    return (int(time.time()) - hours * 3600) // 7200 * 7200


def _auto_hours(out):
    return float(_auto_line(out).split("-> ")[1].split("h")[0])


def test_auto_reaches_back_to_a_partial_window_no_later_pass_covered(tmp_path, cluster, capsys):
    shard = tmp_path / store.shard_name(int(time.time()))
    _window_at(shard, _aligned_hours_ago(30), "partial", ago=29)
    _window_at(shard, _aligned_hours_ago(6), "complete", ago=2)
    assert cli.main(["collect", "--store", str(tmp_path), "--since", "auto", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert _auto_hours(out) >= 30, _auto_line(out)
    assert "a partial window from" in _auto_line(out)


def test_auto_leaves_a_partial_window_that_a_later_pass_covered(tmp_path, cluster, capsys):
    shard = tmp_path / store.shard_name(int(time.time()))
    _window_at(shard, _aligned_hours_ago(30), "partial", ago=29, until=29.5)
    _window_at(shard, _aligned_hours_ago(34), "complete", ago=2, until=2.5,
               partitions=("kempner", "kempner_h100"))
    assert cli.main(["collect", "--store", str(tmp_path), "--since", "auto", "--dry-run"]) == 0
    assert _auto_hours(capsys.readouterr().out) < 12


def test_auto_keeps_a_partial_window_that_an_earlier_slice_did_not_reach(
        tmp_path, cluster, capsys):
    shard = tmp_path / store.shard_name(int(time.time()))
    _window_at(shard, _aligned_hours_ago(30), "partial", ago=29, until=29.5)
    _window_at(shard, _aligned_hours_ago(34), "complete", ago=2, until=31)
    assert cli.main(["collect", "--store", str(tmp_path), "--since", "auto", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert _auto_hours(out) >= 30, _auto_line(out)
    assert "a partial window from" in _auto_line(out)


def test_auto_keeps_a_partial_window_that_another_scope_collected(tmp_path, cluster, capsys):
    shard = tmp_path / store.shard_name(int(time.time()))
    _window_at(shard, _aligned_hours_ago(30), "partial", ago=29, until=29.5)
    _window_at(shard, _aligned_hours_ago(34), "complete", ago=2, until=2.5,
               partitions=("gpu",))
    _window_at(shard, _aligned_hours_ago(32), "complete", ago=1, until=1.5,
               metrics=("power",))
    assert cli.main(["collect", "--store", str(tmp_path), "--since", "auto", "--dry-run"]) == 0
    assert _auto_hours(capsys.readouterr().out) >= 30


def test_a_pass_that_records_catalogs_covers_an_earlier_one_whose_list_did_not(
        tmp_path, cluster, capsys):
    shard = tmp_path / store.shard_name(int(time.time()))
    _window_at(shard, _aligned_hours_ago(30), "partial", ago=29, until=29.5,
               metrics=("smact", "tensor", "gpu_utilization", "cpu"))
    _window_at(shard, _aligned_hours_ago(34), "complete", ago=2, until=2.5,
               metrics=store.scoped_metrics(("smact",), ("cpu",)))
    assert cli.main(["collect", "--store", str(tmp_path), "--since", "auto", "--dry-run"]) == 0
    assert _auto_hours(capsys.readouterr().out) < 12


def test_a_pass_that_records_catalogs_is_still_held_to_an_earlier_one_that_did(
        tmp_path, cluster, capsys):
    shard = tmp_path / store.shard_name(int(time.time()))
    _window_at(shard, _aligned_hours_ago(30), "partial", ago=29, until=29.5,
               metrics=store.scoped_metrics(("smact", "tensor"), ("cpu",)))
    _window_at(shard, _aligned_hours_ago(34), "complete", ago=2, until=2.5,
               metrics=store.scoped_metrics(("smact",), ("cpu",)))
    assert cli.main(["collect", "--store", str(tmp_path), "--since", "auto", "--dry-run"]) == 0
    assert _auto_hours(capsys.readouterr().out) >= 30


def test_auto_keeps_a_partial_window_that_a_pass_recorded_without_its_interval_follows(
        tmp_path, cluster, capsys):
    shard = tmp_path / store.shard_name(int(time.time()))
    _window_at(shard, _aligned_hours_ago(30), "partial", ago=29)
    _window_at(shard, _aligned_hours_ago(34), "complete", ago=2)
    assert cli.main(["collect", "--store", str(tmp_path), "--since", "auto", "--dry-run"]) == 0
    assert _auto_hours(capsys.readouterr().out) >= 30


def _passes(shard):
    with closing(store.connect(str(shard), read_only=True)) as db, db:
        return db.execute("SELECT status, partitions FROM scrape_windows").fetchall()


def _partitioned(cluster):
    """sacct that answers only for the partitions asked about, as the real one does."""
    def runs_ending_in(began, ended, partitions, timeout, report_failures=False):
        found = [r for r in cluster.runs if began <= r.end <= ended and r.partition in partitions]
        return (found, cluster.failures) if report_failures else found
    return runs_ending_in


def test_a_collect_of_another_partition_in_the_same_window_keeps_a_failed_run_owing(
        tmp_path, cluster, endpoint, monkeypatch, capsys):
    monkeypatch.setattr(collect, "runs_ending_in", _partitioned(cluster))
    now = int(time.time())
    monkeypatch.setattr(time, "time", lambda: now)
    failed, other = _Run(41, now - 7 * 3600, now - 6 * 3600), _Run(43, now - 7 * 3600,
                                                                   now - 6 * 3600)
    other.partition = "gpu"
    cluster.runs = [failed, other]
    endpoint.refused[41] = "query timed out after 30s"
    assert cli.main(["collect", "--store", str(tmp_path), "--since", "8h"]) == 1
    endpoint.refused.clear()
    assert cli.main(["collect", "--store", str(tmp_path), "--since", "8h",
                     "--partition", "gpu"]) == 0
    shard = tmp_path / store.shard_name(failed.end)
    assert [status for status, _parts in _passes(shard)] == ["partial"], _passes(shard)
    capsys.readouterr()

    assert cli.main(["collect", "--store", str(tmp_path), "--since", "auto", "--dry-run"]) == 0
    assert "a partial window from" in _auto_line(capsys.readouterr().out)
    assert cli.main(["collect", "--store", str(tmp_path), "--since", "auto"]) == 0
    assert _archived(shard) == [41, 43]
    assert [status for status, _parts in _passes(shard)] == ["complete"]
    capsys.readouterr()
    assert cli.main(["collect", "--store", str(tmp_path), "--since", "auto", "--dry-run"]) == 0
    assert "partial window" not in _auto_line(capsys.readouterr().out)


def test_a_window_owing_a_retired_partition_is_cleared_only_by_naming_it(
        tmp_path, cluster, endpoint, monkeypatch, capsys):
    monkeypatch.setattr(collect, "runs_ending_in", _partitioned(cluster))
    now = int(time.time())
    monkeypatch.setattr(time, "time", lambda: now)
    cluster.runs = [_Run(41, now - 7 * 3600, now - 6 * 3600)]
    endpoint.refused[41] = "query timed out after 30s"
    assert cli.main(["collect", "--store", str(tmp_path), "--since", "8h"]) == 1
    endpoint.refused.clear()
    cluster.partitions = ["gpu", "kempner"]
    auto = ["collect", "--store", str(tmp_path), "--since", "auto"]

    assert cli.main(auto) == 0
    capsys.readouterr()
    assert cli.main(auto + ["--dry-run"]) == 0
    assert "a partial window from" in _auto_line(capsys.readouterr().out), (
        "a collect without the removed partition cleared a window that named it")
    assert cli.main(auto + ["--retired-partition", "kempner"]) == 2
    assert "sinfo still lists it" in capsys.readouterr().err
    assert cli.main(auto + ["--retired-partition", "kempner_h100"]) == 0
    capsys.readouterr()
    assert cli.main(auto + ["--dry-run"]) == 0
    assert "partial window" not in _auto_line(capsys.readouterr().out)
    shard = tmp_path / store.shard_name(now - 6 * 3600)
    assert _passes(shard) == [("complete", "kempner,kempner_h100")]
    assert _archived(shard) == [41]


def _owed_in(directory):
    return cli._owing_since(str(directory), jconfig.get_config(), cli.settings.load(None), 0)


def _august_debt(tmp_path, cluster, endpoint):
    """A slice of August that failed one run, recorded as owing in the archive."""
    third = collect.slice_of("2026-08", 3)
    cluster.runs = [_Run(41, third[0], third[0] + 3600)]
    endpoint.refused[41] = "query timed out after 30s"
    assert cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08",
                     "--slice", "3"]) == 1
    endpoint.refused.clear()
    with closing(store.connect(str(tmp_path / "series-2026-08.sqlite3"))) as db, db:
        db.execute("UPDATE scrape_windows SET collected_at = ?", (_hours_ago(1),))
        db.commit()
    owed = _owed_in(tmp_path)
    assert owed is not None and third[0] - 7200 < owed <= third[0]
    return owed


def test_an_earlier_slice_collected_later_does_not_clear_a_failed_one(
        tmp_path, cluster, endpoint, capsys):
    owed = _august_debt(tmp_path, cluster, endpoint)
    first = collect.slice_of("2026-08", 1)
    cluster.runs = [_Run(50, first[0], first[0] + 3600)]
    assert cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08",
                     "--slice", "1"]) == 0
    assert _owed_in(tmp_path) == owed, "a slice that ended before the failed run cleared it"


def test_a_collect_of_other_partitions_later_does_not_clear_a_failed_one(
        tmp_path, cluster, endpoint, monkeypatch, capsys):
    owed = _august_debt(tmp_path, cluster, endpoint)
    monkeypatch.setattr(collect, "runs_ending_in", _partitioned(cluster))
    other = _Run(50, AUGUST + 3600, AUGUST + 7200)
    other.partition = "gpu"
    cluster.runs.append(other)
    assert cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08",
                     "--partition", "gpu"]) == 0
    assert _owed_in(tmp_path) == owed, "a collect of another partition cleared it"

    assert cli.main(["collect", "--store", str(tmp_path), "--month", "2026-08"]) == 0
    assert _owed_in(tmp_path) is None, "a covering collect of its own scope left it owing"
    assert _archived(tmp_path / "series-2026-08.sqlite3") == [41, 50]


def test_a_merged_part_does_not_replace_a_pass_the_shard_still_owes(tmp_path):
    start = _aligned_hours_ago(30)
    shard = tmp_path / "series-shard.sqlite3"
    part = tmp_path / "part.sqlite3"
    _window_at(shard, start, "partial", ago=29, until=29.5)
    _window_at(part, start, "complete", ago=1, until=40, partitions=("gpu",))
    with closing(store.connect(str(shard))) as db, db:
        store.merge_into(db, str(part))
    assert _passes(shard) == [("partial", "kempner")]


def test_auto_gives_up_on_a_partial_window_older_than_its_cap(tmp_path, cluster, capsys):
    shard = tmp_path / store.shard_name(int(time.time()))
    _window_at(shard, _aligned_hours_ago(9 * 24), "partial", ago=9 * 24)
    _window_at(shard, _aligned_hours_ago(6), "complete", ago=2)
    assert cli.main(["collect", "--store", str(tmp_path), "--since", "auto", "--dry-run"]) == 0
    assert _auto_hours(capsys.readouterr().out) < 12


def test_a_lock_that_fails_to_close_neither_changes_the_outcome_nor_stays_held(monkeypatch,
                                                                               capsys):
    class Stale:
        def close(self):
            raise OSError("stale file handle")

    monkeypatch.setattr(cli, "_HELD", [Stale()])
    assert cli.main(["slices", "2026-03"]) == 0
    assert capsys.readouterr().out.strip() == "5"
    assert cli._HELD == []
