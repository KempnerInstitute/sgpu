import csv
import dataclasses
import io
from contextlib import closing

import pytest

from sgpu.scope import config, dcgm, select, sources, store
from sgpu.scope.dcgm import JobGpuData
from sgpu.scope.prometheus import PrometheusClient
from sgpu.scope.report import RenderOptions
from sgpu.scope.slurm import JobRecord
from sgpu.scope.timeseries import JobSeries

STEP = 60
START = 1_787_477_443
END = START + 9 * STEP



@pytest.fixture(autouse=True)
def _close_every_backend(monkeypatch):
    """Close the worker each StoreBackend starts, so none outlives its test."""
    made = []
    real = sources.StoreBackend.__init__

    def tracked(self, *args, **kwargs):
        real(self, *args, **kwargs)
        made.append(self)

    monkeypatch.setattr(sources.StoreBackend, "__init__", tracked)
    yield
    for backend in made:
        backend.close()


def _job(jobid="41", raw=41, state="COMPLETED", start=START, end=END):
    return store.Job(jobid_raw=raw, run_start=start, jobid=jobid, state=state,
                     partition="kempner", user="alice", account="lab",
                     gpu_model="NVIDIA H200", gpus_alloc=1, nodes=1,
                     started_at=start, ended_at=end, elapsed_s=end - start)


def _frag(metric, unit="GPU-a", level="gpu", first=START, n=10):
    return store.Fragment(jobid_raw=41, run_start=START, level=level, unit=unit,
                          metric=metric, first_stamp=first,
                          values=[float(i) for i in range(n)])


def _shard(path, metrics=("smact",), job=None, complete=True, step=STEP, n=10,
           figures=None, asked=None, pin=STEP, host_asked=(), host=()):
    job = job if job is not None else _job()
    with closing(store.connect(str(path))) as db, db:
        store.pin_grid(db, 7200, pin, "")
        store.write_run(
            db, cluster="", job=job, step=step,
            cards=[store.Card(job.jobid_raw, job.run_start, "GPU-a", "n1", "0",
                              "NVIDIA H200", False)],
            fragments=[_frag(m, first=job.run_start, n=n) for m in metrics]
            + [_frag(m, unit="n1", level="host", first=job.run_start, n=n) for m in host],
            figures=figures if figures is not None else
            [store.Figure("job", "", m, 5.0) for m in metrics],
            complete=complete,
            metrics=store.scoped_metrics(asked if asked is not None else metrics, host_asked))
        store.mark_window(
            db, cluster="", window_start=(START // 7200) * 7200, window_seconds=7200,
            step=STEP,
            metrics=store.scoped_metrics(asked if asked is not None else metrics, host_asked),
            partitions=("kempner",), status="complete", counters={}, presence="bare")
    return path


class _Rec:
    def __init__(self, jobid="41", raw=41, start=START, end=END, unfinished=False):
        self.jobid, self.jobid_raw = jobid, raw
        self.start, self.end, self.duration = start, end, end - start
        self.unfinished = unfinished
        self.gpus, self.state = 1, "COMPLETED"


class _Spec:
    def __init__(self, key, header, metric=None):
        self.key, self.header = key, header
        self.metric = metric or ("DCGM_" + key.upper())


SPECS = [_Spec("smact", "SM_ACT%")]


def _backend(tmp_path, **kw):
    return sources.StoreBackend([str(tmp_path)], nolock=True, timeout=5.0, **kw)


def test_a_fully_stored_run_is_a_hit(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3")
    assert _backend(tmp_path).covers(_Rec(), SPECS, window=None, step=None)


def test_a_run_that_was_never_marked_collected_is_a_miss(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3", complete=False)
    assert not _backend(tmp_path).covers(_Rec(), SPECS, window=None, step=None)


def test_a_job_the_record_says_is_unfinished_is_never_served(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3")
    assert not _backend(tmp_path).covers(_Rec(unfinished=True), SPECS,
                                         window=None, step=None)


def test_a_run_missing_one_requested_metric_is_a_miss_not_a_partial_answer(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3", metrics=("smact",))
    wanted = [_Spec("smact", "SM_ACT%"), _Spec("tensor", "TENSOR%")]
    assert not _backend(tmp_path).covers(_Rec(), wanted, window=None, step=None)


def test_a_window_wider_than_what_is_stored_is_a_miss(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3", n=10)
    long_run = _Rec(end=START + 40 * STEP)
    assert not _backend(tmp_path).covers(long_run, SPECS, window=None, step=None)


def test_a_stored_step_coarser_than_the_one_asked_for_is_a_miss(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3", step=300)
    assert not _backend(tmp_path).covers(_Rec(), SPECS, window=None, step=60)


def test_with_no_step_asked_for_the_step_the_shard_was_pinned_to_is_the_one_read(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3", step=120, pin=120)
    backend = _backend(tmp_path, sampling_period=60)
    assert backend.covers(_Rec(), SPECS, window=None, step=None)
    assert not backend.covers(_Rec(), SPECS, window=None, step=60)
    found = backend.series(_Rec(), SPECS, [], None, None)
    stamps = sorted(next(iter(found.gpu.values())))
    assert {b - a for a, b in zip(stamps, stamps[1:])} == {120}


def test_an_unreadable_shard_is_a_miss_not_an_exception(tmp_path):
    bad = tmp_path / "series-2026-08.sqlite3"
    bad.write_bytes(b"this is not a database")
    assert not _backend(tmp_path).covers(_Rec(), SPECS, window=None, step=None)


def test_a_directory_that_does_not_exist_is_a_miss(tmp_path):
    assert not sources.StoreBackend([str(tmp_path / "nope")], nolock=True,
                                    timeout=5.0).covers(_Rec(), SPECS, None, None)


def test_the_first_timeout_stops_that_location_being_asked_again(tmp_path):
    backend = _backend(tmp_path)
    site, = backend._sites
    backend._give_up(site, "wedged")
    assert backend.dead, "the only location failed, so the archive cannot answer"
    assert not backend.covers(_Rec(), SPECS, None, None)
    assert "wedged" in backend.why


def test_one_stalled_location_does_not_write_off_the_others(tmp_path):
    primary = tmp_path / "primary"
    replica = tmp_path / "replica"
    primary.mkdir()
    replica.mkdir()
    _shard(replica / "series-2026-08.sqlite3")

    backend = sources.StoreBackend([str(primary), str(replica)], nolock=True, timeout=5.0)
    first, second = backend._sites
    backend._give_up(first, "wedged")

    assert not backend.dead, "one bad location must not be a dead archive"
    assert backend.covers(_Rec(), SPECS, None, None), "the replica did not answer"
    assert "wedged" in backend.why and first.name in backend.why
    assert not second.dead, "the healthy location was written off too"


def test_a_follow_up_question_goes_back_to_the_copy_that_answered(tmp_path):
    primary = tmp_path / "primary"
    replica = tmp_path / "replica"
    primary.mkdir()
    replica.mkdir()
    _shard(primary / "series-2026-08.sqlite3")
    _shard(replica / "series-2026-08.sqlite3")
    backend = sources.StoreBackend([str(primary), str(replica)], nolock=True, timeout=5.0)

    held = backend._find(_Rec())
    assert held is not None
    owner = backend._owner(held.path)
    assert owner is not None and owner.path == str(primary), "the first hit should win"
    assert backend._owner("/somewhere/else/series-2026-08.sqlite3") is None


def test_shards_are_walked_newest_first_and_stop_at_the_first_hit(tmp_path):
    _shard(tmp_path / "series-2026-07.sqlite3")
    _shard(tmp_path / "series-2026-08.sqlite3")
    backend = _backend(tmp_path)
    got = backend.summary([_Rec()], SPECS)
    assert "41" in got
    assert backend.opened and backend.opened[0].endswith("series-2026-08.sqlite3")


def test_a_users_own_directory_is_asked_before_the_sites(tmp_path):
    mine, theirs = tmp_path / "mine", tmp_path / "site"
    mine.mkdir(), theirs.mkdir()
    _shard(theirs / "series-2026-08.sqlite3",
           figures=[store.Figure("job", "", "smact", 99.0)])
    _shard(mine / "series-2026-08.sqlite3",
           figures=[store.Figure("job", "", "smact", 11.0)])
    backend = sources.StoreBackend([str(mine), str(theirs)], nolock=True, timeout=5.0)
    got = backend.summary([_Rec()], SPECS)
    assert got["41"].overall["SM_ACT%"] == pytest.approx(11.0)


def test_a_summary_hit_rebuilds_what_dcgm_for_job_would_have_returned(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3",
           figures=[store.Figure("job", "", "smact", 40.0),
                    store.Figure("gpu", "n1/0", "smact", 40.0),
                    store.Figure("node", "n1", "smact", 40.0)])
    got = _backend(tmp_path).summary([_Rec()], SPECS)["41"]
    assert got.overall["SM_ACT%"] == pytest.approx(40.0)
    assert got.per_gpu[("n1", "0")]["SM_ACT%"] == pytest.approx(40.0)
    assert got.per_node["n1"]["SM_ACT%"] == pytest.approx(40.0)


def test_a_series_hit_rebuilds_the_stamps_from_first_stamp_and_step(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3", n=10)
    got = _backend(tmp_path).series(_Rec(), SPECS, [], window=None, step=None)
    assert got is not None
    stamps = sorted(got.gpu["GPU-a"])
    assert stamps[0] == START and stamps[1] == START + STEP
    assert got.gpu["GPU-a"][START]["SM_ACT%"] == pytest.approx(0.0)
    assert got.gpu["GPU-a"][START + STEP]["SM_ACT%"] == pytest.approx(1.0)


def test_a_gap_comes_back_as_no_sample_at_all_not_as_a_zero(tmp_path):
    with closing(store.connect(str(tmp_path / "series-2026-08.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, STEP, "")
        store.write_run(db, cluster="", job=_job(end=START + 2 * STEP), step=STEP,
                        cards=[store.Card(41, START, "GPU-a", "n1")],
                        fragments=[store.Fragment(
                            41, START, "gpu", "GPU-a", "smact", START,
                            [1.0, float("nan"), 3.0])],
                        figures=[store.Figure("job", "", "smact", 2.0)])
        store.mark_window(db, cluster="", window_start=(START // 7200) * 7200,
                          window_seconds=7200, step=STEP, metrics=("smact",),
                          partitions=(), status="complete", counters={}, presence="bare")
    got = _backend(tmp_path).series(_Rec(end=START + 2 * STEP), SPECS, [], None, None)
    cells = got.gpu["GPU-a"]
    assert "SM_ACT%" in cells[START]
    assert START + STEP not in cells or "SM_ACT%" not in cells[START + STEP]
    assert cells[START + 2 * STEP]["SM_ACT%"] == pytest.approx(3.0)


def test_a_narrower_window_is_sliced_rather_than_refused(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3", n=10)
    got = _backend(tmp_path).series(_Rec(), SPECS, [], window=3 * STEP, step=None)
    assert got is not None
    stamps = sorted(got.gpu["GPU-a"])
    assert stamps[0] >= START + 6 * STEP, "the window was not applied"
    assert stamps[-1] == START + 9 * STEP


def test_a_spec_that_shares_a_series_does_not_make_the_run_a_miss(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3", metrics=("power",),
           asked=("power", "pwrmax"))
    wanted = [_Spec("power", "POWER_W"), _Spec("pwrmax", "PWRmax_W")]
    for spec in wanted:
        spec.metric = "DCGM_FI_DEV_POWER_USAGE"
    assert _backend(tmp_path).covers(_Rec(), wanted, window=None, step=None)


def test_two_genuinely_different_series_are_still_both_required(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3", metrics=("power",), asked=("power",))
    wanted = [_Spec("power", "POWER_W"), _Spec("smact", "SM_ACT%")]
    wanted[0].metric, wanted[1].metric = "DCGM_FI_DEV_POWER_USAGE", "DCGM_FI_PROF_SM_ACTIVE"
    assert not _backend(tmp_path).covers(_Rec(), wanted, window=None, step=None)


def test_a_summary_is_refused_when_a_requested_figure_is_not_stored(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3", metrics=("smact",), asked=("smact",),
           figures=[store.Figure("job", "", "smact", 40.0)])
    wanted = [_Spec("smact", "SM_ACT%"), _Spec("tensor", "TENSOR%")]
    assert _backend(tmp_path).summary([_Rec()], wanted) == {}


def test_a_summary_is_served_when_every_requested_figure_is_stored(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3", metrics=("smact", "tensor"),
           figures=[store.Figure("job", "", "smact", 40.0),
                    store.Figure("job", "", "tensor", 3.0)])
    wanted = [_Spec("smact", "SM_ACT%"), _Spec("tensor", "TENSOR%")]
    got = _backend(tmp_path).summary([_Rec()], wanted)
    assert set(got) == {"41"}
    assert got["41"].overall == {"SM_ACT%": 40.0, "TENSOR%": 3.0}


def test_a_key_that_means_different_things_in_the_two_catalogs_is_kept_apart(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3", metrics=("mem",), host_asked=("mem",))
    gpu = [_Spec("mem", "GMEM_GB", "DCGM_FI_DEV_FB_USED")]
    host = [_Spec("mem", "MEM%", "cgroup_memory_rss_bytes")]
    got = _backend(tmp_path).series(_Rec(), gpu, host, None, None)
    headers = set().union(*[set(c) for c in got.gpu["GPU-a"].values()])
    assert headers == {"GMEM_GB"}, "the host catalog's header leaked into the GPU half"


def test_a_derived_column_is_recomputed_rather_than_read_back(tmp_path):
    with closing(store.connect(str(tmp_path / "series-2026-08.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, STEP, "")
        store.write_run(
            db, cluster="", job=_job(end=START + STEP), step=STEP,
            cards=[store.Card(41, START, "GPU-a", "n1")],
            fragments=[store.Fragment(41, START, "gpu", "GPU-a", "mem", START, [10.0, 10.0]),
                       store.Fragment(41, START, "gpu", "GPU-a", "memtot", START,
                                      [100.0, 100.0])],
            figures=[store.Figure("job", "", "mem", 10.0)])
        store.mark_window(db, cluster="", window_start=(START // 7200) * 7200,
                          window_seconds=7200, step=STEP, metrics=("mem", "memtot"),
                          partitions=(), status="complete", counters={}, presence="bare")
    gpu = [_Spec("mem", "GMEM_GB", "DCGM_FI_DEV_FB_USED"),
           _Spec("memtot", "GMEM_TOTAL_GB", "DCGM_FI_DEV_FB_TOTAL")]
    got = _backend(tmp_path).series(_Rec(end=START + STEP), gpu, [], None, None)
    cells = got.gpu["GPU-a"][START]
    assert "GMEM%" in cells, "the derived column was never rebuilt"
    assert cells["GMEM%"] == pytest.approx(10.0)


def test_a_derived_summary_figure_is_served_from_the_store_not_dropped(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3", metrics=("mem", "memtot"),
           figures=[store.Figure("job", "", "mem", 10.0),
                    store.Figure("job", "", "memtot", 80.0),
                    store.Figure("job", "", "gmempct", 12.5)])
    wanted = [_Spec("mem", "GMEM_GB", "DCGM_FI_DEV_FB_USED"),
              _Spec("memtot", "GMEM_TOTAL_GB", "DCGM_FI_DEV_FB_TOTAL")]
    got = _backend(tmp_path).summary([_Rec()], wanted)
    assert got, "the run was refused"
    assert got["41"].overall.get("GMEM%") == pytest.approx(12.5)


def test_the_backend_tallies_what_it_served_and_what_it_did_not(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3")
    sources.reset_tally()
    backend = _backend(tmp_path)
    backend.summary([_Rec(), _Rec(jobid="99", raw=99)], SPECS)
    served, live = sources.tally()
    assert (served, live) == (1, 1)


def test_via_claims_the_store_only_when_it_answered_everything(tmp_path):
    sources.reset_tally()
    assert sources.via() == ""
    sources.note_served()
    assert sources.via() == "store"
    sources.note_live()
    assert sources.via() == "", "a mixed selection claimed the archive for all of it"


def test_the_tally_survives_being_read_twice(tmp_path):
    sources.reset_tally()
    sources.note_served()
    assert sources.via() == "store" and sources.via() == "store"


def _asked(path, keys, job=None, metrics=("smact",), figures=None, legacy=False,
           window_start=(START // 7200) * 7200):
    """A run holding ``metrics``, under a pass that recorded asking for ``keys``.

    The pass records them on the run and on its window. A ``legacy`` pass records its window
    list without catalogs and nothing on the run, as collectors did before.
    """
    job = job if job is not None else _job()
    with closing(store.connect(str(path))) as db, db:
        store.pin_grid(db, 7200, STEP, "")
        store.write_run(
            db, cluster="", job=job, step=STEP,
            cards=[store.Card(job.jobid_raw, job.run_start, "GPU-a", "n1")],
            fragments=[_frag(m, first=job.run_start) for m in metrics],
            figures=figures if figures is not None else
            [store.Figure("job", "", m, 5.0) for m in metrics],
            metrics=() if legacy else store.scoped_metrics(keys, ()))
        store.mark_window(db, cluster="", window_start=window_start,
                          window_seconds=7200, step=STEP,
                          metrics=tuple(keys) if legacy else store.scoped_metrics(keys, ()),
                          partitions=("kempner",), status="complete", counters={},
                          presence="bare")
    return path


def test_a_list_without_catalogs_does_not_prove_a_metric_was_asked_for(tmp_path):
    _asked(tmp_path / "series-2026-08.sqlite3", keys=("smact", "tensor"), metrics=("smact",),
           legacy=True)
    wanted = [_Spec("smact", "SM_ACT%"), _Spec("tensor", "TENSOR%")]
    assert not _backend(tmp_path).covers(_Rec(), wanted, None, None), (
        "a list that names every catalog metric was taken as proof tensor was collected")
    assert _backend(tmp_path).summary([_Rec()], wanted) == {}


def test_a_list_without_catalogs_still_serves_a_run_holding_every_metric_asked_for(tmp_path):
    _asked(tmp_path / "series-2026-08.sqlite3", keys=("smact", "tensor"),
           metrics=("smact", "tensor"), legacy=True)
    wanted = [_Spec("smact", "SM_ACT%"), _Spec("tensor", "TENSOR%")]
    assert _backend(tmp_path).covers(_Rec(), wanted, None, None)
    assert "41" in _backend(tmp_path).summary([_Rec()], wanted)


def test_one_list_without_catalogs_in_a_shard_proves_nothing_for_its_runs(tmp_path):
    path = _asked(tmp_path / "series-2026-08.sqlite3", keys=("smact", "tensor"),
                  metrics=("smact",))
    _asked(path, keys=("smact", "tensor"), metrics=("smact",), legacy=True,
           window_start=(START // 7200 - 1) * 7200)
    wanted = [_Spec("smact", "SM_ACT%"), _Spec("tensor", "TENSOR%")]
    assert not _backend(tmp_path).covers(_Rec(), wanted, None, None)
    assert _backend(tmp_path).covers(_Rec(), [_Spec("smact", "SM_ACT%")], None, None)


def test_a_window_list_proves_nothing_for_a_run_that_recorded_none(tmp_path):
    """A pass that skips a run it holds does not fetch what it adds, though its window lists it."""
    with closing(store.connect(str(tmp_path / "series-2026-08.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, STEP, "")
        store.write_run(db, cluster="", job=_job(), step=STEP,
                        cards=[store.Card(41, START, "GPU-a", "n1")],
                        fragments=[_frag("smact")],
                        figures=[store.Figure("job", "", "smact", 5.0)])
        store.mark_window(db, cluster="", window_start=(START // 7200) * 7200,
                          window_seconds=7200, step=STEP,
                          metrics=store.scoped_metrics(("smact", "tensor"), ()),
                          partitions=("kempner",), status="complete", counters={},
                          presence="bare")
    wanted = [_Spec("smact", "SM_ACT%"), _Spec("tensor", "TENSOR%")]
    assert not _backend(tmp_path).covers(_Rec(), wanted, None, None), (
        "the window list was taken as proof tensor was collected for a run that never asked")
    assert _backend(tmp_path).summary([_Rec()], wanted) == {}
    assert _backend(tmp_path).covers(_Rec(), [_Spec("smact", "SM_ACT%")], None, None)


def test_a_host_metric_does_not_stand_for_the_gpu_metric_of_the_same_name(tmp_path):
    path = tmp_path / "series-2026-08.sqlite3"
    _asked(path, keys=("smact",))
    with closing(store.connect(str(path))) as db, db:
        db.execute("UPDATE archived_jobs SET metrics = ?",
                   (",".join(store.scoped_metrics(("smact",), ("mem",))),))
    wanted = [_Spec("smact", "SM_ACT%"), _Spec("mem", "GMEM_GB", "DCGM_FI_DEV_FB_USED")]
    assert not _backend(tmp_path).covers(_Rec(), wanted, None, None)


CPU = _Spec("cpu", "CPU%", "cgroup_cpu_total_seconds")
CACHE = _Spec("cache", "CACHE%", "cgroup_memory_cache_bytes")


def test_a_host_metric_the_collector_asked_for_is_served_and_one_it_did_not_is_not(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3", host_asked=("cpu",))
    backend = _backend(tmp_path)
    found = backend.series(_Rec(), SPECS, [CPU], None, None)
    assert found is not None and found.host == {}, (
        "a host metric the collector asked for was not answered from the archive")
    assert backend.series(_Rec(), SPECS, [CPU, CACHE], None, None) is None, (
        "a host metric the collector never asked for was answered as absent")


def test_a_list_without_catalogs_proves_only_the_host_series_the_run_holds(tmp_path):
    path = tmp_path / "series-2026-08.sqlite3"
    _shard(path, host=("cpu",))
    with closing(store.connect(str(path))) as db, db:
        db.execute("UPDATE archived_jobs SET metrics = ''")
        db.execute("UPDATE scrape_windows SET metrics = 'smact,mem,cpu,cache'")
    backend = _backend(tmp_path)
    found = backend.series(_Rec(), SPECS, [CPU], None, None)
    assert found is not None and found.host["n1"][START]["CPU%"] == pytest.approx(0.0)
    assert backend.series(_Rec(), SPECS, [CACHE], None, None) is None
    mem = _Spec("mem", "MEM%", "cgroup_memory_rss_bytes")
    assert backend.series(_Rec(), SPECS, [mem], None, None) is None, (
        "the GPU key mem in an old list was taken as the host metric mem")


def test_a_metric_the_hardware_never_published_does_not_make_the_run_a_miss(tmp_path):
    _asked(tmp_path / "series-2026-08.sqlite3", keys=("smact", "tensor"),
           metrics=("smact",))
    wanted = [_Spec("smact", "SM_ACT%"), _Spec("tensor", "TENSOR%")]
    assert _backend(tmp_path).covers(_Rec(), wanted, None, None)
    assert "41" in _backend(tmp_path).summary([_Rec()], wanted)


def test_a_metric_the_collector_never_asked_for_is_still_a_miss(tmp_path):
    _asked(tmp_path / "series-2026-08.sqlite3", keys=("smact",), metrics=("smact",))
    wanted = [_Spec("smact", "SM_ACT%"), _Spec("tensor", "TENSOR%")]
    assert not _backend(tmp_path).covers(_Rec(), wanted, None, None)
    assert _backend(tmp_path).summary([_Rec()], wanted) == {}


def test_a_run_that_recorded_nothing_it_asked_for_proves_only_what_it_holds(tmp_path):
    with closing(store.connect(str(tmp_path / "series-2026-08.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, STEP, "")
        store.write_run(db, cluster="", job=_job(), step=STEP,
                        cards=[store.Card(41, START, "GPU-a", "n1")],
                        fragments=[_frag("smact")],
                        figures=[store.Figure("job", "", "smact", 1.0)])
    assert _backend(tmp_path).covers(_Rec(), SPECS, None, None)
    wanted = [_Spec("smact", "SM_ACT%"), _Spec("tensor", "TENSOR%")]
    assert not _backend(tmp_path).covers(_Rec(), wanted, None, None)


def test_a_run_with_cards_but_no_samples_is_not_an_empty_answer(tmp_path):
    with closing(store.connect(str(tmp_path / "series-2026-08.sqlite3"))) as db, db:
        store.pin_grid(db, 7200, STEP, "")
        store.write_run(db, cluster="", job=_job(), step=STEP,
                        cards=[store.Card(41, START, "GPU-a", "n1")])
    backend = _backend(tmp_path)
    assert not backend.answered_empty(_Rec()), (
        "a run whose cards were found answered for tensor as having no samples")
    assert backend.series(_Rec(), [_Spec("tensor", "TENSOR%")], [], None, None) is None


def test_a_derived_column_is_not_required_to_have_been_asked_for(tmp_path):
    _asked(tmp_path / "series-2026-08.sqlite3", keys=("mem", "memtot"),
           metrics=("mem", "memtot"))
    wanted = [_Spec("mem", "GMEM_GB", "DCGM_FI_DEV_FB_USED"),
              _Spec("memtot", "GMEM_TOTAL_GB", "DCGM_FI_DEV_FB_TOTAL")]
    assert _backend(tmp_path).covers(_Rec(), wanted, None, None)


def _empty_shard(path, series=True):
    job = _job()
    with closing(store.connect(str(path))) as db, db:
        store.pin_grid(db, 7200, STEP, "")
        store.write_run(db, cluster="", job=job, step=STEP, fragments=[], figures=[],
                        series=series)
        store.mark_window(
            db, cluster="", window_start=(START // 7200) * 7200, window_seconds=7200,
            step=STEP, metrics=("smact",), partitions=("kempner",),
            status="complete", counters={}, presence="bare")
    return path


def test_a_run_the_archive_proved_empty_is_not_requeried(tmp_path):
    _empty_shard(tmp_path / "series-2026-08.sqlite3")
    backend = _backend(tmp_path)
    assert backend.answered_empty(_Rec())


def test_that_emptiness_counts_as_served_not_live(tmp_path):
    _empty_shard(tmp_path / "series-2026-08.sqlite3")
    sources.reset_tally()
    backend = _backend(tmp_path)
    backend.summary([_Rec()], SPECS)
    served, live = sources.tally()
    assert (served, live) == (1, 0), (served, live)


def test_a_run_recorded_WITHOUT_series_is_still_requeried(tmp_path):
    _empty_shard(tmp_path / "series-2026-08.sqlite3", series=False)
    assert not _backend(tmp_path).answered_empty(_Rec())


def test_a_run_whose_fetch_never_completed_is_still_requeried(tmp_path):
    job = _job()
    path = tmp_path / "series-2026-08.sqlite3"
    with closing(store.connect(str(path))) as db, db:
        store.pin_grid(db, 7200, STEP, "")
        store.write_run(db, cluster="", job=job, step=STEP, fragments=[], figures=[],
                        complete=False)
    assert not _backend(tmp_path).answered_empty(_Rec())


def test_the_flag_puts_it_back_on_the_endpoint(tmp_path):
    _empty_shard(tmp_path / "series-2026-08.sqlite3")
    assert not _backend(tmp_path, requery_empty=True).answered_empty(_Rec())


def test_a_shard_too_old_to_say_is_requeried(tmp_path):
    path = _empty_shard(tmp_path / "series-2026-08.sqlite3")
    with closing(store.connect(str(path))) as db, db:
        db.execute("ALTER TABLE archived_jobs DROP COLUMN series_at")
    assert not _backend(tmp_path).answered_empty(_Rec())


def test_a_run_the_archive_does_not_hold_is_still_a_miss(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3")
    assert not _backend(tmp_path).answered_empty(_Rec(jobid="99", raw=99))


def _empty_record():
    return JobRecord(jobid="41", state="COMPLETED", name="train", runtime="", nodes="1",
                     gpus=1, stats={}, start=START, end=END, duration=END - START,
                     jobid_raw="41", cluster="", user="alice", partition="kempner")


def test_a_run_proved_empty_is_an_empty_answer_and_a_miss_is_no_answer(tmp_path):
    _empty_shard(tmp_path / "series-2026-08.sqlite3")
    record, other = _empty_record(), dataclasses.replace(_empty_record(), jobid="99",
                                                         jobid_raw="99")
    backend = _backend(tmp_path)
    assert backend.summary([record, other], SPECS) == {"41": JobGpuData()}
    assert backend.series(record, SPECS, [], None, None) == JobSeries(jobid="41", user="alice")
    assert backend.series(other, SPECS, [], None, None) is None
    again = _backend(tmp_path, requery_empty=True)
    assert again.summary([record], SPECS) == {}
    assert again.series(record, SPECS, [], None, None) is None


class _Nothing:
    def __init__(self, path):
        self.kind = "matrix" if path.endswith("query_range") else "vector"

    def json(self):
        return {"status": "success", "data": {"resultType": self.kind, "result": []}}


class _Endpoint(PrometheusClient):
    """A Prometheus that records each request and answers it with no series."""

    def __init__(self):
        super().__init__("http://prometheus.invalid", 60, 5)
        self.asked = []

    def _get(self, path, params, timeout):
        self.asked.append(params.get("query"))
        return _Nothing(path)


def _archived(tmp_path, monkeypatch, allowed):
    """A configuration naming the archive, and a client that fails unless ``allowed``."""
    endpoint = _Endpoint()

    def client_from_config(cfg, timeout):
        if not allowed:
            raise AssertionError("a run the archive proved empty reached Prometheus")
        return endpoint

    monkeypatch.setattr(select, "client_from_config", client_from_config)
    monkeypatch.setattr(config, "_discover_site_jobstats_dir", lambda: None)
    _empty_shard(tmp_path / "series-2026-08.sqlite3")
    cfg = dataclasses.replace(config.get_config(),
                              store=config.Store(path=(str(tmp_path),), timeout=5))
    return cfg, endpoint


@pytest.mark.parametrize("requery", [False, True])
def test_the_summary_asks_prometheus_about_a_run_proved_empty_only_when_told_to(
        tmp_path, monkeypatch, requery):
    cfg, endpoint = _archived(tmp_path, monkeypatch, allowed=requery)
    backend = select.store_backend(cfg, select.Request(mode=select.FINISHED,
                                                       requery_empty=requery))
    chunks = iter([(["41"], {"41": _empty_record()})])
    (_ids, _records, data), = list(select._enrich(
        chunks, cfg, 5, 1, list(dcgm.catalog().default_specs), backend=backend))
    assert data == {"41": JobGpuData()}
    assert bool(endpoint.asked) is requery


@pytest.mark.parametrize("requery", [False, True])
def test_a_time_series_asks_prometheus_about_a_run_proved_empty_only_when_told_to(
        tmp_path, monkeypatch, capsys, requery):
    cfg, endpoint = _archived(tmp_path, monkeypatch, allowed=requery)
    record = _empty_record()
    monkeypatch.setattr(select, "select_jobs", lambda selection, timeout: (["41"], "job 41"))
    monkeypatch.setattr(select, "fetch", lambda jobids, timeout, **_kw: {"41": record})
    drawn = []
    monkeypatch.setattr(select, "dcgm_timeseries",
                        lambda series, specs, options, out=None: drawn.extend(series))
    select.emit_timeseries(
        select.Request(mode=select.FINISHED, jobids=["41"], requery_empty=requery), cfg, 5, 1,
        list(dcgm.catalog().default_specs), None, RenderOptions(view="all"))
    assert drawn == []
    assert "warn: job 41 has no GPU samples" in capsys.readouterr().err
    assert bool(endpoint.asked) is requery


def _one_card_measured(path):
    """A run on cards GPU-a and GPU-b whose shard holds samples for GPU-a only."""
    keys = [spec.key for spec in dcgm.catalog().default_specs]
    with closing(store.connect(str(path))) as db, db:
        store.pin_grid(db, 7200, STEP, "")
        store.write_run(
            db, cluster="", job=_job()._replace(gpus_alloc=2), step=STEP,
            cards=[store.Card(41, START, "GPU-a", "n1", "0", "NVIDIA H200"),
                   store.Card(41, START, "GPU-b", "n1", "1", "NVIDIA H200")],
            fragments=[_frag(key) for key in keys],
            figures=[store.Figure("job", "", key, 5.0) for key in keys])
        store.mark_window(
            db, cluster="", window_start=(START // 7200) * 7200, window_seconds=7200,
            step=STEP, metrics=store.scoped_metrics(keys, ()), partitions=("kempner",),
            status="complete", counters={}, presence="bare")
    return path


def _offline_archive(tmp_path, monkeypatch):
    """A configuration naming the archive in tmp_path, with Prometheus out of reach."""
    def client_from_config(cfg, timeout):
        raise AssertionError("the archive held this run, yet Prometheus was asked")

    record = dataclasses.replace(_empty_record(), gpus=2)
    monkeypatch.setattr(select, "client_from_config", client_from_config)
    monkeypatch.setattr(config, "_discover_site_jobstats_dir", lambda: None)
    monkeypatch.setattr(select, "select_jobs", lambda selection, timeout: (["41"], "job 41"))
    monkeypatch.setattr(select, "fetch", lambda jobids, timeout, **_kw: {"41": record})
    _one_card_measured(tmp_path / "series-2026-08.sqlite3")
    return dataclasses.replace(config.get_config(),
                               store=config.Store(path=(str(tmp_path),), timeout=5)), record


def test_a_card_without_samples_keeps_an_empty_sample_map_as_a_live_fetch_does(tmp_path):
    _one_card_measured(tmp_path / "series-2026-08.sqlite3")
    found = _backend(tmp_path).series(_Rec(), list(dcgm.catalog().default_specs), [],
                                      None, None)
    assert set(found.gpus) == {"GPU-a", "GPU-b"}
    assert found.gpu["GPU-b"] == {}
    assert found.gpu["GPU-a"], "the measured card lost its samples"


@pytest.mark.parametrize("combined", [True, False])
def test_a_finished_view_shows_a_card_without_samples_as_missing_data(
        tmp_path, monkeypatch, combined):
    cfg, _record = _offline_archive(tmp_path, monkeypatch)
    out = io.StringIO()
    select.emit_timeseries(
        select.Request(mode=select.FINISHED, jobids=["41"]), cfg, 5, 1,
        list(dcgm.catalog().default_specs), None,
        RenderOptions(view="all", csv=True, combined=combined, uuids=combined,
                      cgroup_specs=[]), out=out)
    rows = list(csv.DictReader(io.StringIO(out.getvalue())))
    assert rows, "the measured card was not rendered"
    assert {row["GPU"] for row in rows} == {"0"}, "the card without samples grew rows"
    assert len(rows) == 10


def test_the_sweeps_measurement_shows_a_card_without_samples_as_missing_data(
        tmp_path, monkeypatch):
    cfg, _record = _offline_archive(tmp_path, monkeypatch)
    found = select.measure_timeseries(
        select.Request(mode=select.JOBIDS, jobids=["41"]), cfg, 5, 1,
        list(dcgm.catalog().default_specs), None, window=None, host_specs=[], uuids=True)
    assert found is not None, "the measured card was dropped with the one without samples"
    assert {row["UUID"] for row in found.rows} == {"GPU-a"}
    assert len(found.rows) == 10


class _Stalled:
    def __init__(self, *args, **kw):
        self.dead = False
        self.why = ""
        self.asked = 0

    def ask(self, op, *args):
        self.asked += 1
        self.dead = True
        self.why = "no answer within 5s"
        return False, self.why

    def close(self):
        pass


@pytest.fixture
def stalled(monkeypatch):
    from sgpu import _bounded
    made = []

    def build(*args, **kw):
        made.append(_Stalled())
        return made[-1]

    monkeypatch.setattr(_bounded, "Client", build)
    return made


def test_a_stalled_archive_is_a_miss_and_not_an_error(tmp_path, stalled):
    _shard(tmp_path / "series-2026-08.sqlite3")
    backend = _backend(tmp_path)
    record = _Rec()
    assert backend.covers(record, [_Spec("util", "GPU%")], None, None) is False
    assert backend.summary([record], [_Spec("util", "GPU%")]) == {}
    assert backend.series(record, [_Spec("util", "GPU%")], [], None, None) is None
    assert backend.answered_empty(record) is False


def test_a_stalled_archive_is_asked_once_and_then_left_alone(tmp_path, stalled):
    _shard(tmp_path / "series-2026-08.sqlite3")
    backend = _backend(tmp_path)
    for n in range(25):
        backend.covers(_Rec(jobid=str(n), raw=n), [_Spec("util", "GPU%")], None, None)
    assert backend.dead
    assert stalled[0].asked == 1, "the archive was asked %d times after giving up" \
        % stalled[0].asked


def test_a_stalled_archive_says_why_in_the_provenance(tmp_path, stalled):
    _shard(tmp_path / "series-2026-08.sqlite3")
    backend = _backend(tmp_path)
    backend.covers(_Rec(), [_Spec("util", "GPU%")], None, None)
    assert "no answer" in backend.why
    assert sources.why() == backend.why, "the process-level tally lost the reason"


def test_a_site_with_no_archive_starts_no_child(monkeypatch):
    from sgpu import _bounded
    started = []
    monkeypatch.setattr(_bounded, "Client",
                        lambda *a, **kw: started.append(1) or _Stalled())
    backend = sources.StoreBackend([], nolock=True, timeout=5.0)
    assert backend.covers(_Rec(), [_Spec("util", "GPU%")], None, None) is False
    assert started == [], "a child was started for an unconfigured archive"


def test_what_crosses_the_pipe_keeps_its_real_class(tmp_path):
    from sgpu.scope import store_worker

    _shard(tmp_path / "series-2026-08.sqlite3")
    backend = _backend(tmp_path)
    held = backend._find(_Rec())
    assert held is not None, "the fixture stopped being a hit; this test proves nothing"
    assert type(held) is store_worker.Held
    assert type(held).__module__ == "sgpu.scope.store_worker", type(held).__module__
    assert isinstance(held.metrics, set) and isinstance(held.asked, set)


def test_the_note_names_the_copy_that_answered_not_the_ones_configured(tmp_path):
    primary = tmp_path / "primary"
    replica = tmp_path / "replica"
    primary.mkdir()
    replica.mkdir()
    _shard(replica / "series-2026-08.sqlite3")

    backend = sources.StoreBackend([str(primary), str(replica)], nolock=True, timeout=5.0)
    assert backend.covers(_Rec(), SPECS, None, None)
    assert sources.served_from() == (str(replica),), sources.served_from()

    assert str(primary) not in sources.served_from()


def test_the_note_does_not_claim_everything_came_from_online_when_a_copy_answered():
    from sgpu.scope.report import store_note

    dead = store_note(0, 12, ("/n/lustre/store", "/n/nfs/backup"),
                      why="store: no answer within 5s")
    assert "unavailable" in dead and "all 12" in dead

    partly = store_note(12, 0, ("/n/nfs/backup",), why="store: no answer within 5s")
    assert "all 12 GPU job(s) from the archive" in partly
    assert "no answer within 5s" in partly, "the failed location went unmentioned"
    assert "measured online" not in partly, partly

    mixed = store_note(8, 4, ("/n/nfs/backup",), why="store: no answer within 5s")
    assert "8 of 12" in mixed and "4 measured online" in mixed
    assert "no answer within 5s" in mixed


def test_a_location_that_stalls_after_the_lookup_does_not_lose_the_job(tmp_path):
    """A copy that stalls after the lookup must not drop the job silently."""
    primary = tmp_path / "primary"
    replica = tmp_path / "replica"
    primary.mkdir()
    replica.mkdir()
    _shard(primary / "series-2026-08.sqlite3")
    _shard(replica / "series-2026-08.sqlite3")
    backend = sources.StoreBackend([str(primary), str(replica)], nolock=True, timeout=5.0)

    held = backend._find(_Rec())
    assert held is not None
    first, second = backend._sites
    assert backend._owner(held.path) is first, "the primary should have answered first"

    backend._give_up(first, "wedged after the lookup")

    rows = backend._payload(held, "figures", lambda copy: ())
    assert rows, "the job was dropped instead of being read from the replica"
    assert not second.dead, "the healthy copy was written off too"
    assert str(replica) in sources.served_from(), (
        "the provenance still names only the copy that stopped answering")


def test_the_relookup_asks_each_remaining_copy_once(tmp_path):
    """A dead copy is skipped by _ask, so the retry cannot cost a timeout per job."""
    primary = tmp_path / "primary"
    replica = tmp_path / "replica"
    primary.mkdir()
    replica.mkdir()
    _shard(primary / "series-2026-08.sqlite3")
    backend = sources.StoreBackend([str(primary), str(replica)], nolock=True, timeout=5.0)

    held = backend._find(_Rec())
    assert held is not None
    first, second = backend._sites
    backend._give_up(first, "wedged")
    backend._give_up(second, "also wedged")

    asked = []
    backend._ask = lambda site, op, *a: asked.append((site.name, op))
    assert backend._elsewhere(held, lambda copy: True) is None
    assert asked == [], "a latched-off copy was asked anyway"


def test_a_job_held_by_no_other_copy_is_still_dropped_quietly(tmp_path):
    """No copy holds the run, so the result must not change."""
    primary = tmp_path / "primary"
    replica = tmp_path / "replica"
    primary.mkdir()
    replica.mkdir()
    _shard(primary / "series-2026-08.sqlite3")
    backend = sources.StoreBackend([str(primary), str(replica)], nolock=True, timeout=5.0)

    held = backend._find(_Rec())
    assert held is not None
    backend._give_up(backend._sites[0], "wedged")
    assert backend._payload(held, "figures", lambda copy: ()) in (None, [], ()), (
        "the replica does not hold this run, so there is nothing to return")


def _primary_and_copy(tmp_path, **copy):
    """A 60 s primary holding smact and tensor that stops after the lookup, and a copy as given."""
    primary, replica = tmp_path / "primary", tmp_path / "replica"
    primary.mkdir()
    replica.mkdir()
    _shard(primary / "series-2026-08.sqlite3", metrics=("smact", "tensor"))
    _shard(replica / "series-2026-08.sqlite3", **copy)
    backend = sources.StoreBackend([str(primary), str(replica)], nolock=True, timeout=5.0)
    held = backend._find(_Rec())
    assert held is not None and backend._owner(held.path) is backend._sites[0]
    backend._give_up(backend._sites[0], "wedged after the lookup")
    return backend


def test_a_copy_on_a_coarser_step_is_refused_for_a_request_that_names_the_finer_one(tmp_path):
    backend = _primary_and_copy(tmp_path, metrics=("smact", "tensor"), step=120, pin=120, n=5)
    assert backend.series(_Rec(), SPECS, [], None, STEP) is None, (
        "a copy stored at 120 s answered a request for 60 s")
    assert sources.tally() == (0, 1), "a refused copy was counted as served from the archive"


def test_a_copy_on_a_coarser_step_keeps_its_own_stamps(tmp_path):
    backend = _primary_and_copy(tmp_path, metrics=("smact", "tensor"), step=120, pin=120, n=5)
    found = backend.series(_Rec(), SPECS, [], None, None)
    assert found is not None, "the copy could serve a request that named no step"
    cells = found.gpu["GPU-a"]
    assert sorted(cells) == [START + i * 120 for i in range(5)], "the samples were relabeled"
    assert cells[START + 120]["SM_ACT%"] == pytest.approx(1.0)


def test_a_copy_missing_a_requested_metric_is_not_read_in_place_of_the_first(tmp_path):
    wanted = [_Spec("smact", "SM_ACT%"), _Spec("tensor", "TENSOR%")]
    backend = _primary_and_copy(tmp_path, metrics=("smact",))
    assert backend.series(_Rec(), wanted, [], None, None) is None
    assert backend.summary([_Rec()], wanted) == {}
    assert sources.tally() == (0, 2)
