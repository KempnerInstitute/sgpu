import os
from contextlib import closing

from sgpu.scope import sources, store, store_worker

STEP = 60
START = 1_787_477_443
END = START + 9 * STEP


def _job(raw, start=START, jobid=None):
    return store.Job(jobid_raw=raw, run_start=start, jobid=jobid or str(raw),
                     state="COMPLETED", partition="kempner", user="alice", account="lab",
                     gpu_model="NVIDIA H200", gpus_alloc=1, nodes=1,
                     started_at=start, ended_at=start + 9 * STEP,
                     elapsed_s=9 * STEP)


def _frag(raw, metric, start=START, n=10):
    return store.Fragment(jobid_raw=raw, run_start=start, level="gpu", unit="GPU-a",
                          metric=metric, first_stamp=start,
                          values=[float(i) for i in range(n)])


def _shard(path, raws, metrics=("smact",), series=True, fragments=True):
    with closing(store.connect(str(path))) as db, db:
        store.pin_grid(db, 7200, STEP, "")
        for raw in raws:
            job = _job(raw)
            store.write_run(
                db, cluster="", job=job, step=STEP,
                cards=[store.Card(raw, START, "GPU-a", "n1", "0", "NVIDIA H200", False)]
                if fragments else [],
                fragments=[_frag(raw, m) for m in metrics] if fragments else [],
                figures=[store.Figure("job", "", m, 5.0) for m in metrics],
                series=series, complete=True)
        store.mark_window(
            db, cluster="", window_start=(START // 7200) * 7200, window_seconds=7200,
            step=STEP, metrics=tuple(metrics), partitions=("kempner",),
            status="complete", counters={}, presence="bare")
    return str(path)


def _fields(held):
    if held is None:
        return None
    return (held.path, held.first_stamp, held.last_stamp, held.step, held.step_max,
            tuple(sorted(held.metrics)), tuple(sorted(held.figures)),
            tuple(sorted(held.asked)), held.run_start, held.jobid_raw)


def _same(one, two):
    return (_fields(one[0]) == _fields(two[0]) and list(one[1]) == list(two[1])
            and bool(one[2]) == bool(two[2]))


def test_one_batch_answers_every_run_as_the_per_run_walk_did(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3", [41, 42])
    _shard(tmp_path / "series-2026-07.sqlite3", [43])
    reader = store_worker.Reader(str(tmp_path), nolock=True, cluster="")
    keys = [(41, START), (42, START), (43, START), (99, START)]

    batched = reader.look_many(keys)
    assert set(batched) == set(keys)
    for key in keys:
        alone = store_worker.Reader(str(tmp_path), nolock=True, cluster="").look(*key)
        assert _same(alone, batched[key]), key

    assert batched[(41, START)][0] is not None
    assert batched[(43, START)][0].path.endswith("series-2026-07.sqlite3")
    assert batched[(99, START)] == (None, [], False), "a miss stopped being a clean miss"


def test_the_newest_shard_still_wins_when_two_hold_the_same_run(tmp_path):
    _shard(tmp_path / "series-2026-07.sqlite3", [41])
    _shard(tmp_path / "series-2026-08.sqlite3", [41])
    reader = store_worker.Reader(str(tmp_path), nolock=True, cluster="")

    held, opened, _ = reader.look_many([(41, START)])[(41, START)]
    assert held.path.endswith("series-2026-08.sqlite3"), held.path
    assert [os.path.basename(p) for p in opened] == ["series-2026-08.sqlite3"], opened


def test_a_run_recorded_empty_does_not_stop_an_older_shard_that_holds_it(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3", [41], fragments=False)
    _shard(tmp_path / "series-2026-07.sqlite3", [41])
    reader = store_worker.Reader(str(tmp_path), nolock=True, cluster="")

    held, opened, empty = reader.look_many([(41, START)])[(41, START)]
    assert held is not None and held.path.endswith("series-2026-07.sqlite3")
    assert empty is True, "the newer shard's empty marker was dropped by the batch"
    assert [os.path.basename(p) for p in opened] == ["series-2026-08.sqlite3",
                                                     "series-2026-07.sqlite3"]


def test_a_run_below_the_series_floor_is_not_an_answer(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3", [41], series=False, fragments=False)
    reader = store_worker.Reader(str(tmp_path), nolock=True, cluster="")
    held, _, empty = reader.look_many([(41, START)])[(41, START)]
    assert held is None
    assert empty is False, "a run nobody looked at was reported as answered-empty"


def test_a_corrupt_shard_costs_only_the_runs_it_would_have_answered(tmp_path):
    _shard(tmp_path / "series-2026-07.sqlite3", [43])
    bad = tmp_path / "series-2026-08.sqlite3"
    bad.write_bytes(b"SQLite format 3\x00" + b"\x00" * 200)
    reader = store_worker.Reader(str(tmp_path), nolock=True, cluster="")

    answers = reader.look_many([(41, START), (43, START)])
    assert answers[(43, START)][0] is not None, "one corrupt shard lost the whole batch"
    assert answers[(41, START)][0] is None


def test_many_runs_cost_one_open_per_shard(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3", list(range(41, 61)))
    _shard(tmp_path / "series-2026-07.sqlite3", [80])
    keys = [(raw, START) for raw in range(41, 61)] + [(80, START), (99, START)]

    opens = []
    real = store.connect

    def counted(path, *a, **kw):
        opens.append(path)
        return real(path, *a, **kw)

    store.connect = counted
    try:
        reader = store_worker.Reader(str(tmp_path), nolock=True, cluster="")
        answers = reader.look_many(keys)
    finally:
        store.connect = real

    assert sum(1 for k in keys if answers[k][0] is not None) == 21
    assert len(opens) == 2, "%d opens for 22 runs across 2 shards" % len(opens)


class _Rec:
    def __init__(self, jobid, raw, start=START, end=END, unfinished=False):
        self.jobid, self.jobid_raw = jobid, raw
        self.start, self.end, self.duration = start, end, end - start
        self.unfinished = unfinished
        self.gpus, self.state = 1, "COMPLETED"


class _Spec:
    def __init__(self, key, header):
        self.key, self.header = key, header
        self.metric = "DCGM_" + key.upper()


SPECS = [_Spec("smact", "SM_ACT%")]


def test_warming_leaves_the_same_answers_the_per_run_path_would_have(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3", [41, 42])
    _shard(tmp_path / "series-2026-07.sqlite3", [43], fragments=False)
    records = [_Rec("41", 41), _Rec("42", 42), _Rec("43", 43), _Rec("99", 99)]

    warmed = sources.StoreBackend([str(tmp_path)], nolock=True, timeout=5.0)
    warmed.warm(records)
    cold = sources.StoreBackend([str(tmp_path)], nolock=True, timeout=5.0)
    try:
        answers = {}
        for record in records:
            hit = warmed.covers(record, SPECS, None, None)
            empty = warmed.answered_empty(record)
            assert hit == cold.covers(record, SPECS, None, None), record.jobid
            assert empty == cold.answered_empty(record), record.jobid
            answers[record.jobid] = (hit, empty)
        assert answers["41"] == (True, False), answers
        assert answers["43"] == (False, True), answers
        assert answers["99"] == (False, False), answers
    finally:
        warmed.close()
        cold.close()


def test_warming_asks_each_location_once_for_the_whole_selection(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3", [41, 42])
    records = [_Rec("41", 41), _Rec("42", 42), _Rec("99", 99)]
    backend = sources.StoreBackend([str(tmp_path)], nolock=True, timeout=5.0)
    asked = []
    real = backend._ask

    def counted(site, op, *args):
        asked.append(op)
        return real(site, op, *args)

    backend._ask = counted
    try:
        backend.warm(records)
        assert asked == ["look_many"], asked
        for record in records:
            backend.covers(record, SPECS, None, None)
        assert asked == ["look_many"], "the per-run path asked again after a warm-up: %s" % asked
    finally:
        backend._ask = real
        backend.close()


def test_warming_skips_an_unfinished_run_as_the_per_run_path_does(tmp_path):
    _shard(tmp_path / "series-2026-08.sqlite3", [41])
    backend = sources.StoreBackend([str(tmp_path)], nolock=True, timeout=5.0)
    try:
        backend.warm([_Rec("41", 41, unfinished=True)])
        assert backend._held == {}, backend._held
        assert not backend.covers(_Rec("41", 41, unfinished=True), SPECS, None, None)
    finally:
        backend.close()


def test_a_copy_still_answers_for_a_run_the_primary_filed_empty(tmp_path):
    primary = tmp_path / "primary"
    replica = tmp_path / "replica"
    primary.mkdir()
    replica.mkdir()
    _shard(primary / "series-2026-08.sqlite3", [41], fragments=False)
    _shard(replica / "series-2026-08.sqlite3", [41])

    backend = sources.StoreBackend([str(primary), str(replica)], nolock=True, timeout=5.0)
    try:
        backend.warm([_Rec("41", 41)])
        assert backend.covers(_Rec("41", 41), SPECS, None, None), (
            "the primary's empty marker hid the copy that held the run")
        assert not backend.answered_empty(_Rec("41", 41))
    finally:
        backend.close()
