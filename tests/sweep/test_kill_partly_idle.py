"""The kill stage refuses a partly idle job read back from the store."""

from sgpu.sweep import kill_jobs, load_store, query


def _stored(tmp_path, gpus_idle):
    path = str(tmp_path / "idle.sqlite3")
    db = load_store.connect(path)
    db.execute(
        "INSERT INTO job_observations (run_id, partition, jobid, user, label, verdict,"
        " qualified, gpu_qualified, observed_at, gpus_alloc, gpus_idle, idle_rule)"
        " VALUES ('R1', 'gpu', '100', 'alice', 'wasteful', 'wasteful', 1, 1, 'R1', 4, ?,"
        " 'any')", (gpus_idle,))
    db.commit()
    db.close()
    handle = query.connect(path)
    try:
        return query.observed(handle, ["R1"])
    finally:
        handle.close()


def test_a_stored_partly_idle_job_is_refused_before_any_measurement(tmp_path):
    record, = _stored(tmp_path, 1)
    assert kill_jobs.revalidate(record, None, None) == kill_jobs.PARTLY_IDLE % (1, 4)


def test_a_stored_fully_idle_job_passes_this_check(tmp_path):
    record, = _stored(tmp_path, 4)
    assert kill_jobs.revalidate(record, None, None) != kill_jobs.PARTLY_IDLE % (4, 4)
