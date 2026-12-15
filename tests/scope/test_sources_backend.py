from contextlib import closing

import pytest

from sgpu import _bounded
from sgpu.scope import sources, store, store_worker

STEP = 60
START = 1_787_477_443
END = START + 9 * STEP


class _Rec:
    def __init__(self, jobid="41", raw=41, start=START, end=END):
        self.jobid, self.jobid_raw, self.start, self.end = jobid, raw, start, end
        self.unfinished = False
        self.gpus, self.state, self.user = 1, "COMPLETED", "alice"


class _Spec:
    def __init__(self, key, header):
        self.key, self.header = key, header
        self.metric = "DCGM_" + key.upper()


SPECS = [_Spec("smact", "SM_ACT%")]


def _shard(path, raws=(41,), figures=None, fragments=True):
    with closing(store.connect(str(path))) as db, db:
        store.pin_grid(db, 7200, STEP, "")
        for raw in raws:
            job = store.Job(jobid_raw=raw, run_start=START, jobid=str(raw), state="COMPLETED",
                            partition="kempner", user="alice", account="lab",
                            gpu_model="NVIDIA H200", gpus_alloc=1, nodes=1,
                            started_at=START, ended_at=END, elapsed_s=END - START)
            store.write_run(
                db, cluster="", job=job, step=STEP,
                cards=[store.Card(raw, START, "GPU-a", "n1", "0", "NVIDIA H200")]
                if fragments else [],
                fragments=[store.Fragment(raw, START, "gpu", "GPU-a", "smact", START,
                                          [float(i) for i in range(10)])] if fragments else [],
                figures=figures if figures is not None else [
                    store.Figure("job", "", "smact", 5.0)])
        store.mark_window(
            db, cluster="", window_start=(START // 7200) * 7200, window_seconds=7200,
            step=STEP, metrics=("smact",), partitions=("kempner",), status="complete",
            counters={}, presence="bare")
    return str(path)


@pytest.fixture
def workers(monkeypatch):
    class Worker:
        made = []
        errors = set()

        def __init__(self, module, timeout, setup=None):
            self.reader = store_worker.Reader(*setup)
            self.root = setup[0]
            self.dead = False
            self.why = ""
            self.asked = []
            Worker.made.append(self)

        def ask(self, op, *args):
            self.asked.append(op)
            if (self.root, op) in Worker.errors:
                return False, "StoreError: series holds 3 sample(s) but the row says 4"
            return True, getattr(self.reader, op)(*args)

        def close(self):
            pass

    monkeypatch.setattr(_bounded, "Client", Worker)
    return Worker


def _backend(*roots, **kw):
    return sources.StoreBackend([str(root) for root in roots], nolock=True, timeout=5.0, **kw)


def _sites(tmp_path, *names):
    paths = []
    for name in names:
        path = tmp_path / name
        path.mkdir()
        paths.append(path)
    return paths


def test_a_worker_error_is_a_miss_for_that_run_but_the_location_stays_in_use(tmp_path,
                                                                            workers):
    _shard(tmp_path / "series-2026-08.sqlite3", raws=(41, 42))
    workers.errors.add((str(tmp_path), "look"))
    backend = _backend(tmp_path)
    assert backend.covers(_Rec(), SPECS, None, None) is False
    assert not backend.dead and backend.why == ""
    workers.errors.clear()
    assert backend.covers(_Rec(jobid="42", raw=42), SPECS, None, None) is True


@pytest.mark.parametrize("record", [_Rec(raw=None), _Rec(start=None), _Rec(raw="41.batch")])
def test_a_record_without_a_usable_id_or_start_never_reaches_a_worker(tmp_path, workers,
                                                                     record):
    _shard(tmp_path / "series-2026-08.sqlite3")
    backend = _backend(tmp_path)
    backend.warm([record])
    assert backend.covers(record, SPECS, None, None) is False
    assert backend.answered_empty(record) is False
    assert workers.made == []


def test_warming_runs_already_held_asks_nothing_more(tmp_path, workers):
    _shard(tmp_path / "series-2026-08.sqlite3")
    backend = _backend(tmp_path)
    backend.warm([_Rec()])
    backend.warm([_Rec(), _Rec()])
    assert workers.made[0].asked == ["look_many"]
    assert backend.covers(_Rec(), SPECS, None, None) is True


def test_a_copy_that_cannot_answer_a_batch_leaves_its_runs_to_the_next_copy(tmp_path,
                                                                           workers):
    primary, replica = _sites(tmp_path, "primary", "replica")
    _shard(primary / "series-2026-08.sqlite3")
    _shard(replica / "series-2026-08.sqlite3")
    workers.errors.add((str(primary), "look_many"))
    backend = _backend(primary, replica)
    backend.warm([_Rec()])
    assert backend.covers(_Rec(), SPECS, None, None) is True
    assert sources.served_from() == (str(replica),)
    assert not backend.dead


def test_with_its_holder_gone_a_run_no_other_copy_holds_yields_nothing(tmp_path, workers):
    empty, holder, broken = _sites(tmp_path, "empty", "holder", "broken")
    empty_shard = _shard(empty / "series-2026-08.sqlite3", fragments=False)
    held_shard = _shard(holder / "series-2026-08.sqlite3")
    _shard(broken / "series-2026-08.sqlite3")
    workers.errors.add((str(broken), "look"))
    backend = _backend(empty, holder, broken)
    held = backend._find(_Rec())
    assert held.path == held_shard
    backend._give_up(backend._sites[1], "wedged after the lookup")
    assert backend._payload(held, "figures", lambda copy: ()) is None
    assert backend.opened == [empty_shard, held_shard]


def test_a_record_without_an_end_time_is_not_served_from_the_archive(tmp_path, workers):
    _shard(tmp_path / "series-2026-08.sqlite3")
    assert _backend(tmp_path).covers(_Rec(end=None), SPECS, None, None) is False


def test_a_stored_run_without_figures_yields_no_summary_row(tmp_path, workers):
    _shard(tmp_path / "series-2026-08.sqlite3", figures=[])
    assert _backend(tmp_path).summary([_Rec()], SPECS) == {}


def test_summary_figures_land_by_level_and_unusable_ones_are_ignored(tmp_path, workers):
    _shard(tmp_path / "series-2026-08.sqlite3", figures=[
        store.Figure("job", "", "smact", 40.0),
        store.Figure("job", "", "tensor", 3.0),
        store.Figure("gpu", "n1/0", "smact", None),
        store.Figure("host", "n1", "smact", 7.0),
        store.Figure("node", "n1", "smact", 41.0),
    ])
    got = _backend(tmp_path).summary([_Rec()], SPECS)["41"]
    assert got.overall == {"SM_ACT%": 40.0}
    assert got.per_gpu == {}
    assert got.per_node == {"n1": {"SM_ACT%": 41.0}}


def test_a_series_for_a_run_the_archive_proved_empty_is_served_as_nothing(tmp_path, workers):
    _shard(tmp_path / "series-2026-08.sqlite3", fragments=False)
    backend = _backend(tmp_path)
    found = backend.series(_Rec(), SPECS, [], None, None)
    assert found is not None and not found.gpus and not found.gpu
    assert sources.tally() == (1, 0)


def test_a_series_the_worker_cannot_read_is_dropped_rather_than_raised(tmp_path, workers):
    _shard(tmp_path / "series-2026-08.sqlite3")
    workers.errors.add((str(tmp_path), "samples"))
    backend = _backend(tmp_path)
    assert backend.series(_Rec(), SPECS, [], None, None) is None
    assert not backend.dead
    assert sources.tally() == (0, 1), "a run the caller measures live was counted as served"
