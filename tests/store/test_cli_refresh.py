from contextlib import closing

import pytest

from sgpu.scope import store
from sgpu.store import cli, collect

AUGUST = 1_785_542_400


class _Run:
    def __init__(self, raw, start, end, account="kempner_lab"):
        self.jobid, self.jobid_raw = str(raw), raw
        self.start, self.end, self.duration = start, end, end - start
        self.state, self.partition, self.account = "COMPLETED", "kempner", account
        self.qos, self.gpu_model = "normal", "NVIDIA H200"
        self.submitted, self.eligible = start - 3600, start - 1800
        self.timelimit, self.timelimit_s = "1-00:00:00", 86400
        self.cpus, self.mem_bytes = 16, 64 * 1024 ** 3


class _Sacct:
    def __init__(self):
        self.runs = []
        self.failures = 0


@pytest.fixture
def sacct(monkeypatch):
    """sinfo and sacct answering from a table the test fills in."""
    state = _Sacct()

    def runs_ending_in(began, ended, partitions, timeout, report_failures=False):
        found = [r for r in state.runs if began <= r.end <= ended]
        return (found, state.failures) if report_failures else found

    monkeypatch.setattr(collect, "known_partitions", lambda timeout: ["kempner"])
    monkeypatch.setattr(collect, "runs_ending_in", runs_ending_in)
    return state


def _shard(path):
    with closing(store.connect(str(path))) as db, db:
        store.pin_grid(db, 7200, 60, "")
        store.write_run(db, cluster="", step=60, job=store.Job(
            jobid_raw=41, run_start=AUGUST, jobid="41", state="COMPLETED", partition="kempner",
            user="alice", account="old_lab", gpus_alloc=1, nodes=1, started_at=AUGUST,
            ended_at=AUGUST + 600, elapsed_s=600))
    return path


def _row(shard, columns):
    with closing(store.connect(str(shard), read_only=True)) as db, db:
        return tuple(db.execute("SELECT %s FROM archived_jobs" % columns).fetchone())


def test_refreshing_a_month_the_archive_does_not_hold_is_an_error(tmp_path, sacct, capsys):
    code = cli.main(["refresh-identity", "--month", "2026-08", "--store", str(tmp_path)])
    assert code == 1
    assert "%s holds nothing for 2026-08" % tmp_path in capsys.readouterr().err


def test_a_month_sacct_only_partly_answered_is_not_used_to_refresh(tmp_path, sacct, capsys):
    shard = _shard(tmp_path / "series-2026-08.sqlite3")
    sacct.runs = [_Run(41, AUGUST, AUGUST + 600)]
    sacct.failures = 1
    code = cli.main(["refresh-identity", "--month", "2026-08", "--store", str(tmp_path)])
    assert code == 1
    assert "refusing to refresh from a partial answer" in capsys.readouterr().err
    assert _row(shard, "account") == ("old_lab",), "a partial answer was written anyway"


def test_a_capacity_sacct_reports_in_a_form_that_is_not_a_number_is_stored_as_zero(
        tmp_path, sacct, capsys):
    shard = _shard(tmp_path / "series-2026-08.sqlite3")
    run = _Run(41, AUGUST, AUGUST + 600, account="new_lab")
    run.cpus, run.mem_bytes = "n/a", ""
    sacct.runs = [run]
    assert cli.main(["refresh-identity", "--month", "2026-08", "--store", str(tmp_path)]) == 0
    assert _row(shard, "account, cpus_alloc, mem_alloc_bytes") == ("new_lab", 0, 0)
    assert "updated 1 of 1 archived run(s)" in capsys.readouterr().out


def test_a_run_sacct_no_longer_knows_is_counted_and_explained(tmp_path, sacct, capsys):
    _shard(tmp_path / "series-2026-08.sqlite3")
    assert cli.main(["refresh-identity", "--month", "2026-08", "--store", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "updated 0 of 1 archived run(s); 0 already current, 1 not in sacct" in out, out
    assert "(purged, or below min_elapsed)" in out
