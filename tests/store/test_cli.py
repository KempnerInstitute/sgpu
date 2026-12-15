import os
import time
import types
from contextlib import closing

import pytest

from sgpu import _sqlitecopy
from sgpu.scope import store
from sgpu.scope.errors import ScopeError
from sgpu.store import cli, collect
from tests.digits import spelled


class _Run:
    def __init__(self, raw, start, end, gpus=1):
        self.jobid, self.jobid_raw = str(raw), raw
        self.start, self.end, self.duration = start, end, end - start
        self.gpus, self.unfinished = gpus, False
        self.state, self.partition, self.user = "COMPLETED", "kempner", "alice"
        self.account, self.gpu_model, self.nodes = "kempner_lab", "NVIDIA H200", "1"
        self.qos = "normal"
        self.submitted, self.eligible = start - 3600, start - 1800
        self.timelimit, self.timelimit_s = "1-00:00:00", 86400
        self.cpus, self.mem_bytes = 16, 64 * 1024 ** 3
        self.stats = {}
        self.cluster = ""


AUGUST = 1_785_542_400


@pytest.fixture
def no_slurm(monkeypatch):
    monkeypatch.setattr(collect, "known_partitions",
                        lambda timeout: ["kempner", "kempner_h100", "kempner_h200"])

    def stub(runs):
        monkeypatch.setattr(
            collect, "runs_ending_in",
            lambda began, ended, *a, **k: (
                [r for r in runs if began <= r.end <= ended], 0))
    return stub


def _argv(store_dir, *rest):
    return ["collect", "--store", str(store_dir), *rest]


def test_a_dry_run_creates_no_shard(tmp_path, no_slurm, capsys):
    no_slurm([_Run(1, AUGUST, AUGUST + 3600)])
    target = tmp_path / "arch"
    target.mkdir()
    assert cli.main(_argv(target, "--month", "2026-08", "--dry-run")) == 0
    assert list(target.glob("*.sqlite3")) == [], "a dry run created a shard"


def test_a_dry_run_reports_the_work_it_would_do_per_shard(tmp_path, no_slurm, capsys):
    no_slurm([_Run(1, AUGUST, AUGUST + 3600), _Run(2, AUGUST, AUGUST + 7200)])
    target = tmp_path / "arch"
    target.mkdir()
    assert cli.main(_argv(target, "--month", "2026-08", "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "2 run(s) ended in" in out
    assert "series-2026-08.sqlite3" in out and "2 run(s)" in out


def test_a_run_is_filed_under_the_shard_its_END_falls_in(tmp_path, no_slurm, capsys):
    no_slurm([_Run(1, AUGUST - 7200, AUGUST + 3600)])
    target = tmp_path / "arch"
    target.mkdir()
    assert cli.main(_argv(target, "--month", "2026-08", "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "series-2026-08.sqlite3" in out
    assert "series-2026-07.sqlite3" not in out


def test_a_month_and_since_are_not_combined(tmp_path, no_slurm, capsys):
    no_slurm([_Run(1, AUGUST, AUGUST + 3600)])
    target = tmp_path / "arch"
    target.mkdir()
    assert cli.main(_argv(target, "--month", "2026-08", "--since", "4h", "--dry-run")) == 0
    assert "1 run(s) ended in" in capsys.readouterr().out


def test_a_month_in_the_future_is_not_an_error(tmp_path, no_slurm, capsys):
    no_slurm([])
    target = tmp_path / "arch"
    target.mkdir()
    assert cli.main(_argv(target, "--month", "2099-01", "--dry-run")) == 0
    assert "has not started" in capsys.readouterr().out


def test_a_malformed_month_is_refused(tmp_path, no_slurm, capsys):
    no_slurm([])
    target = tmp_path / "arch"
    target.mkdir()
    assert cli.main(_argv(target, "--month", "2026-13", "--dry-run")) == 2


def test_a_settled_out_range_yields_nothing_rather_than_a_short_series(tmp_path, no_slurm,
                                                                      capsys):
    import time as _t
    no_slurm([_Run(1, int(_t.time()) - 120, int(_t.time()) - 60)])
    target = tmp_path / "arch"
    target.mkdir()
    assert cli.main(_argv(target, "--since", "1h", "--dry-run")) == 0
    assert "0 run(s) ended in" in capsys.readouterr().out


def test_status_of_an_empty_directory_says_so_rather_than_failing(tmp_path, capsys):
    assert cli.main(["status", "--store", str(tmp_path)]) == 0
    assert "no shards" in capsys.readouterr().out


@pytest.fixture
def stub_fetch(monkeypatch):
    fetched = []

    def fake(client, record, specs, host_specs, timeout, step):
        fetched.append(int(record.jobid_raw))
        return collect.RunData(job=collect.job_of(record), cards=[], nodes=[],
                               fragments=[], figures=[], step=60)

    monkeypatch.setattr(collect, "fetch_run", fake)
    monkeypatch.setattr("sgpu.scope.prometheus.client_from_config",
                        lambda cfg, timeout: types.SimpleNamespace(sampling_period=60))
    return fetched


def _floor(monkeypatch, value, series=""):
    from sgpu.store import settings as store_settings
    real = store_settings.load

    def loaded(*a, **k):
        chosen = real(*a, **k)
        chosen.min_elapsed = value
        chosen.series_min_elapsed = series
        chosen.collect_to = ""
        return chosen

    monkeypatch.setattr(store_settings, "load", loaded)


def _held(shard, column):
    with closing(store.connect(str(shard), read_only=True)) as db, db:
        return {r[0]: r[1] for r in db.execute(
            "SELECT jobid_raw, %s FROM archived_jobs" % column)}


def test_a_run_under_the_series_floor_is_recorded_without_ever_being_fetched(
        tmp_path, no_slurm, stub_fetch, monkeypatch, capsys):
    long_run, short_run = _Run(1, AUGUST, AUGUST + 7200), _Run(2, AUGUST, AUGUST + 300)
    no_slurm([long_run, short_run])
    target = tmp_path / "arch"
    target.mkdir()
    _floor(monkeypatch, "0s", series="30m")
    assert cli.main(_argv(target, "--month", "2026-08")) == 0
    assert stub_fetch == [1], "the short run was fetched despite being under the series floor"
    assert set(_held(target / "series-2026-08.sqlite3", "collected_at")) == {1, 2}


def test_the_two_markers_say_which_half_a_run_got(
        tmp_path, no_slurm, stub_fetch, monkeypatch, capsys):
    no_slurm([_Run(1, AUGUST, AUGUST + 7200), _Run(2, AUGUST, AUGUST + 300)])
    target = tmp_path / "arch"
    target.mkdir()
    _floor(monkeypatch, "0s", series="30m")
    assert cli.main(_argv(target, "--month", "2026-08")) == 0
    shard = target / "series-2026-08.sqlite3"
    assert all(_held(shard, "collected_at").values()), "a run was left unrecorded"
    series = _held(shard, "series_at")
    assert series[1] and not series[2], "series_at does not distinguish the two halves"


def test_lowering_the_series_floor_picks_up_exactly_the_runs_that_owe_series(
        tmp_path, no_slurm, stub_fetch, monkeypatch, capsys):
    no_slurm([_Run(1, AUGUST, AUGUST + 7200), _Run(2, AUGUST, AUGUST + 300)])
    target = tmp_path / "arch"
    target.mkdir()

    _floor(monkeypatch, "0s", series="30m")
    assert cli.main(_argv(target, "--month", "2026-08")) == 0
    assert stub_fetch == [1]

    _floor(monkeypatch, "0s", series="")
    assert cli.main(_argv(target, "--month", "2026-08")) == 0
    out = capsys.readouterr().out
    assert stub_fetch == [1, 2], "the short run was not picked up by the lower floor"
    assert "1 skipped" in out, "the long run was fetched a second time"


def test_a_repeated_round_under_the_series_floor_fetches_nothing_again(
        tmp_path, no_slurm, stub_fetch, monkeypatch, capsys):
    no_slurm([_Run(2, AUGUST, AUGUST + 300)])
    target = tmp_path / "arch"
    target.mkdir()
    _floor(monkeypatch, "0s", series="30m")
    assert cli.main(_argv(target, "--month", "2026-08")) == 0
    capsys.readouterr()
    assert cli.main(_argv(target, "--month", "2026-08")) == 0
    assert "1 skipped" in capsys.readouterr().out
    assert stub_fetch == [], "a thin run reached the endpoint"


def test_a_window_of_only_thin_runs_still_converges(
        tmp_path, no_slurm, stub_fetch, monkeypatch, capsys):
    no_slurm([_Run(2, AUGUST, AUGUST + 300), _Run(3, AUGUST, AUGUST + 600)])
    target = tmp_path / "arch"
    target.mkdir()
    _floor(monkeypatch, "0s", series="30m")
    assert cli.main(_argv(target, "--month", "2026-08")) == 0
    out = capsys.readouterr().out
    assert "NOT REACHED" not in out, out
    assert "2 recorded without series" in out, out


def _mark(shard, ago_seconds, cluster=""):
    from sgpu.scope import store as ss
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ",
                          time.gmtime(int(time.time()) - ago_seconds))
    with closing(ss.connect(str(shard))) as db, db:
        ss.pin_grid(db, 7200, 60, cluster)
        ss.mark_window(db, cluster=cluster, window_start=AUGUST, window_seconds=7200,
                       step=60, metrics=["smact"], partitions=["kempner"],
                       status="complete", counters={}, presence="bare")
        db.execute("UPDATE scrape_windows SET collected_at = ?", (stamp,))
        db.commit()


def _chosen_since(capsys):
    line = [ln for ln in capsys.readouterr().out.splitlines() if "--since auto ->" in ln]
    assert line, "auto did not say what it chose"
    return line[0]


def test_auto_on_an_archive_that_has_never_collected_takes_the_floor_not_the_cap(
        tmp_path, no_slurm, capsys):
    no_slurm([])
    target = tmp_path / "arch"
    target.mkdir()
    assert cli.main(_argv(target, "--since", "auto", "--dry-run")) == 0
    said = _chosen_since(capsys)
    assert "nothing collected here yet" in said, said
    hours = float(said.split("-> ")[1].split("h")[0])
    assert hours < 12, "an empty archive reached for history it should leave to the backfill"


def test_auto_widens_to_cover_an_outage(tmp_path, no_slurm, capsys):
    target = tmp_path / "arch"
    target.mkdir()
    no_slurm([])
    _mark(target / "series-2026-08.sqlite3", ago_seconds=30 * 3600)
    assert cli.main(_argv(target, "--since", "auto", "--dry-run")) == 0
    said = _chosen_since(capsys)
    assert "last collect 30.0h ago" in said, said
    assert float(said.split("-> ")[1].split("h")[0]) >= 30


def test_auto_stays_small_while_the_collector_keeps_up(tmp_path, no_slurm, capsys):
    target = tmp_path / "arch"
    target.mkdir()
    no_slurm([])
    _mark(target / "series-2026-08.sqlite3", ago_seconds=3600)
    assert cli.main(_argv(target, "--since", "auto", "--dry-run")) == 0
    said = _chosen_since(capsys)
    hours = float(said.split("-> ")[1].split("h")[0])
    assert 1 < hours < 12, said


def test_auto_is_capped_however_long_the_absence(tmp_path, no_slurm, capsys):
    target = tmp_path / "arch"
    target.mkdir()
    no_slurm([])
    _mark(target / "series-2026-08.sqlite3", ago_seconds=400 * 86400)
    assert cli.main(_argv(target, "--since", "auto", "--dry-run")) == 0
    hours = float(_chosen_since(capsys).split("-> ")[1].split("h")[0])
    assert hours <= cli.AUTO_SINCE_CAP / 3600.0 + 0.1


def test_auto_reads_invocations_and_not_a_window_grid(tmp_path, no_slurm, capsys):
    target = tmp_path / "arch"
    target.mkdir()
    no_slurm([])
    _mark(target / "series-2026-08.sqlite3", ago_seconds=1800)
    assert cli.main(_argv(target, "--since", "auto", "--dry-run")) == 0
    hours = float(_chosen_since(capsys).split("-> ")[1].split("h")[0])
    assert hours < 12, "a single invocation row was read as a grid full of gaps"


def test_a_second_collect_into_one_archive_is_refused(tmp_path, no_slurm, monkeypatch, capsys):
    import fcntl
    no_slurm([])
    target = tmp_path / "arch"
    target.mkdir()
    holder = open(target / cli.LOCK_NAME, "a+")
    fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        assert cli.main(_argv(target, "--month", "2026-08")) == 2
        assert "another collect, merge or refresh-identity is already writing" in (
            capsys.readouterr().err)
    finally:
        holder.close()


def test_two_slices_writing_their_OWN_files_do_not_contend(tmp_path, no_slurm, monkeypatch,
                                                          capsys):
    import fcntl
    no_slurm([])
    parts = tmp_path / "parts"
    parts.mkdir()
    mine, theirs = parts / "31-2026-08-2.sqlite3", parts / "33-2026-08-4.sqlite3"
    holder = open(str(theirs) + cli.OUT_LOCK_SUFFIX, "a+")
    fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        assert cli.main(["collect", "--month", "2026-08", "--out", str(mine)]) == 0, (
            "a slice was refused by a sibling writing a different file")
    finally:
        holder.close()


def test_two_collects_into_ONE_out_file_still_contend(tmp_path, no_slurm, monkeypatch, capsys):
    import fcntl
    no_slurm([])
    parts = tmp_path / "parts"
    parts.mkdir()
    mine = parts / "31-2026-08-2.sqlite3"
    holder = open(str(mine) + cli.OUT_LOCK_SUFFIX, "a+")
    fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        assert cli.main(["collect", "--month", "2026-08", "--out", str(mine)]) == 2
        assert "another collect, merge or refresh-identity is already writing" in (
            capsys.readouterr().err)
    finally:
        holder.close()


def test_an_out_lock_is_never_mistaken_for_a_part(tmp_path):
    assert not cli._PART_RE.match("31-2026-08-2.sqlite3" + cli.OUT_LOCK_SUFFIX)
    assert cli._PART_RE.match("31-2026-08-2.sqlite3")


def test_the_lock_is_released_when_the_command_ends(tmp_path, no_slurm, monkeypatch, capsys):
    no_slurm([])
    target = tmp_path / "arch"
    target.mkdir()
    assert cli.main(_argv(target, "--month", "2026-08")) == 0
    assert cli.main(_argv(target, "--month", "2026-08")) == 0, "the lock outlived its command"
    assert not cli._HELD, "a lock was left held"


def test_a_dry_run_takes_no_lock(tmp_path, no_slurm, monkeypatch, capsys):
    no_slurm([])
    target = tmp_path / "arch"
    target.mkdir()
    assert cli.main(_argv(target, "--month", "2026-08", "--dry-run")) == 0
    assert not (target / cli.LOCK_NAME).exists(), "a dry run created a lockfile"


def test_a_later_round_with_a_lower_floor_collects_what_the_first_skipped(
        tmp_path, no_slurm, stub_fetch, monkeypatch, capsys):
    long_run, short_run = _Run(1, AUGUST, AUGUST + 7200), _Run(2, AUGUST, AUGUST + 300)
    no_slurm([long_run, short_run])
    target = tmp_path / "arch"
    target.mkdir()

    _floor(monkeypatch, "30m")
    assert cli.main(_argv(target, "--month", "2026-08")) == 0
    assert stub_fetch == [1], "the first round collected the short run too"

    _floor(monkeypatch, "0s")
    assert cli.main(_argv(target, "--month", "2026-08")) == 0
    out = capsys.readouterr().out
    assert stub_fetch == [1, 2], "the second round did not pick up the short run"
    assert "1 skipped" in out, "the long run was fetched a second time"


def test_a_repeated_round_at_the_same_floor_fetches_nothing(
        tmp_path, no_slurm, stub_fetch, monkeypatch, capsys):
    no_slurm([_Run(1, AUGUST, AUGUST + 7200)])
    target = tmp_path / "arch"
    target.mkdir()
    _floor(monkeypatch, "0s")
    assert cli.main(_argv(target, "--month", "2026-08")) == 0
    assert cli.main(_argv(target, "--month", "2026-08")) == 0
    assert stub_fetch == [1], "a second identical round refetched the run"


def test_raising_the_floor_later_does_not_delete_what_was_collected(
        tmp_path, no_slurm, stub_fetch, monkeypatch, capsys):
    no_slurm([_Run(1, AUGUST, AUGUST + 300)])
    target = tmp_path / "arch"
    target.mkdir()
    _floor(monkeypatch, "0s")
    assert cli.main(_argv(target, "--month", "2026-08")) == 0
    _floor(monkeypatch, "30m")
    assert cli.main(_argv(target, "--month", "2026-08")) == 0
    with closing(store.connect(str(next(target.glob("*.sqlite3"))), read_only=True)) as db, db:
        held = db.execute("SELECT COUNT(*) FROM archived_jobs").fetchone()[0]
    assert held == 1, "raising the floor removed a run that had been collected"


def test_slices_reports_how_many_a_month_has(capsys):
    assert cli.main(["slices", "2026-03"]) == 0
    assert capsys.readouterr().out.strip() == "5"
    assert cli.main(["slices", "2026-02"]) == 0
    assert capsys.readouterr().out.strip() == "4"


def test_slices_prints_a_bare_number_for_the_shell(capsys):
    assert cli.main(["slices", "2026-07"]) == 0
    out = capsys.readouterr().out
    assert out.strip().isdigit() and out.count("\n") == 1


def test_slices_refuses_a_month_that_is_not_one(capsys):
    assert cli.main(["slices", "2026-13"]) == 2


def _write_part(path, jobid_raw, ended):
    from sgpu.scope import store as ss
    with closing(ss.connect(str(path))) as db, db:
        ss.pin_grid(db, 7200, 60, "")
        ss.write_run(
            db, cluster="", step=60,
            job=ss.Job(jobid_raw=jobid_raw, run_start=ended - 600, jobid=str(jobid_raw),
                       state="COMPLETED", partition="kempner", user="alice", account="lab",
                       gpu_model="H200", gpus_alloc=1, nodes=1, started_at=ended - 600,
                       ended_at=ended, elapsed_s=600),
            cards=[ss.Card(jobid_raw, ended - 600, "GPU-a", "n1")],
            fragments=[ss.Fragment(jobid_raw, ended - 600, "gpu", "GPU-a", "smact",
                                   ended - 600, [1.0, 2.0])],
            figures=[ss.Figure("job", "", "smact", 1.5)])


MARCH = 1_772_323_200


def test_merge_files_each_part_under_the_month_its_runs_ended_in(tmp_path, capsys):
    parts, into = tmp_path / "parts", tmp_path / "arch"
    parts.mkdir(), into.mkdir()
    _write_part(parts / "01-2026-03-1.sqlite3", 41, MARCH + 3600)
    (parts / "01-2026-03-1.sqlite3.done").write_text("")
    assert cli.main(["merge", "--parts", str(parts), "--into", str(into)]) == 0
    assert (into / "series-2026-03.sqlite3").exists()


def test_merge_combines_every_slice_of_a_month_into_one_shard(tmp_path, capsys):
    parts, into = tmp_path / "parts", tmp_path / "arch"
    parts.mkdir(), into.mkdir()
    for i, raw in enumerate((41, 42, 43), start=1):
        _write_part(parts / ("0%d-2026-03-%d.sqlite3" % (i, i)), raw, MARCH + i * 86400)
        (parts / ("0%d-2026-03-%d.sqlite3.done" % (i, i))).write_text("")
    assert cli.main(["merge", "--parts", str(parts), "--into", str(into)]) == 0
    with closing(store.connect(str(into / "series-2026-03.sqlite3"), read_only=True)) as db, db:
        assert db.execute("SELECT COUNT(*) FROM archived_jobs").fetchone()[0] == 3
    assert len(list(into.glob("*.sqlite3"))) == 1


def test_merge_is_safe_to_run_twice(tmp_path, capsys):
    parts, into = tmp_path / "parts", tmp_path / "arch"
    parts.mkdir(), into.mkdir()
    _write_part(parts / "01-2026-03-1.sqlite3", 41, MARCH + 3600)
    (parts / "01-2026-03-1.sqlite3.done").write_text("")
    assert cli.main(["merge", "--parts", str(parts), "--into", str(into)]) == 0
    assert cli.main(["merge", "--parts", str(parts), "--into", str(into)]) == 0
    with closing(store.connect(str(into / "series-2026-03.sqlite3"), read_only=True)) as db, db:
        assert db.execute("SELECT COUNT(*) FROM gpu_scrapes").fetchone()[0] == 1


def test_merge_leaves_the_parts_alone_unless_told_otherwise(tmp_path, capsys):
    parts, into = tmp_path / "parts", tmp_path / "arch"
    parts.mkdir(), into.mkdir()
    _write_part(parts / "01-2026-03-1.sqlite3", 41, MARCH + 3600)
    (parts / "01-2026-03-1.sqlite3.done").write_text("")
    assert cli.main(["merge", "--parts", str(parts), "--into", str(into)]) == 0
    assert (parts / "01-2026-03-1.sqlite3").exists()


def test_merge_can_be_asked_what_it_would_do(tmp_path, capsys):
    parts, into = tmp_path / "parts", tmp_path / "arch"
    parts.mkdir(), into.mkdir()
    _write_part(parts / "01-2026-03-1.sqlite3", 41, MARCH + 3600)
    (parts / "01-2026-03-1.sqlite3.done").write_text("")
    assert cli.main(["merge", "--parts", str(parts), "--into", str(into),
                     "--dry-run"]) == 0
    assert list(into.glob("*.sqlite3")) == []
    assert "2026-03" in capsys.readouterr().out


def test_a_part_whose_name_disagrees_with_its_dates_is_refused(tmp_path, capsys):
    parts, into = tmp_path / "parts", tmp_path / "arch"
    parts.mkdir(), into.mkdir()
    _write_part(parts / "01-2026-07-1.sqlite3", 41, MARCH + 3600)
    (parts / "01-2026-07-1.sqlite3.done").write_text("")
    assert cli.main(["merge", "--parts", str(parts), "--into", str(into)]) == 1
    err = capsys.readouterr()
    assert "2026-03" in (err.out + err.err) and "2026-07" in (err.out + err.err)


def test_a_part_still_being_collected_is_left_for_next_time(tmp_path, capsys):
    parts, into = tmp_path / "parts", tmp_path / "arch"
    parts.mkdir(), into.mkdir()
    _write_part(parts / "01-2026-03-1.sqlite3", 41, MARCH + 3600)
    assert cli.main(["merge", "--parts", str(parts), "--into", str(into)]) == 0
    assert list(into.glob("*.sqlite3")) == [], "a part with no .done was merged"
    assert "still collecting" in capsys.readouterr().out


def test_a_part_marked_done_is_folded(tmp_path, capsys):
    parts, into = tmp_path / "parts", tmp_path / "arch"
    parts.mkdir(), into.mkdir()
    _write_part(parts / "01-2026-03-1.sqlite3", 41, MARCH + 3600)
    (parts / "01-2026-03-1.sqlite3.done").write_text("")
    assert cli.main(["merge", "--parts", str(parts), "--into", str(into)]) == 0
    assert (into / "series-2026-03.sqlite3").exists()


@pytest.mark.parametrize("stem", spelled("01-2026-03-1"), ids=ascii)
def test_a_part_named_in_digits_other_than_ascii_is_no_part(tmp_path, capsys, stem):
    parts, into = tmp_path / "parts", tmp_path / "arch"
    parts.mkdir(), into.mkdir()
    name = stem + ".sqlite3"
    _write_part(parts / name, 41, MARCH + 3600)
    (parts / (name + ".done")).write_text("")
    assert cli.main(["merge", "--parts", str(parts), "--into", str(into)]) == 0
    assert list(into.glob("*.sqlite3")) == []
    assert "no part" in capsys.readouterr().out.lower()


def test_merge_says_it_found_nothing_rather_than_failing(tmp_path, capsys):
    parts, into = tmp_path / "parts", tmp_path / "arch"
    parts.mkdir(), into.mkdir()
    assert cli.main(["merge", "--parts", str(parts), "--into", str(into)]) == 0
    assert "no part" in capsys.readouterr().out.lower()


def test_stopping_on_for_with_work_left_is_not_a_clean_exit(tmp_path, no_slurm,
                                                            stub_fetch, monkeypatch, capsys):
    no_slurm([_Run(i, AUGUST, AUGUST + 7200) for i in range(1, 6)])
    target = tmp_path / "arch"
    target.mkdir()
    _floor(monkeypatch, "0s")
    ticks = iter([0.0] + [1e9] * 1000)
    monkeypatch.setattr("time.monotonic", lambda: next(ticks))
    code = cli.main(_argv(target, "--month", "2026-08", "--for", "60s"))
    assert code == cli.STOPPED_EARLY, "an early stop reported success"
    assert "stopping on --for" in capsys.readouterr().out


def test_stopping_on_for_with_nothing_left_is_a_clean_exit(tmp_path, no_slurm,
                                                           stub_fetch, monkeypatch, capsys):
    no_slurm([_Run(1, AUGUST, AUGUST + 7200)])
    target = tmp_path / "arch"
    target.mkdir()
    _floor(monkeypatch, "0s")
    assert cli.main(_argv(target, "--month", "2026-08", "--for", "1h")) == 0


def test_a_finished_slice_reports_success(tmp_path, no_slurm, stub_fetch, monkeypatch):
    no_slurm([_Run(1, AUGUST, AUGUST + 7200)])
    target = tmp_path / "arch"
    target.mkdir()
    _floor(monkeypatch, "0s")
    assert cli.main(_argv(target, "--month", "2026-08")) == 0


def test_an_enumeration_failure_is_not_reported_as_nothing_to_do(tmp_path, monkeypatch,
                                                                 capsys):
    monkeypatch.setattr(collect, "runs_ending_in", lambda *a, **k: ([], 1))
    target = tmp_path / "arch"
    target.mkdir()
    code = cli.main(_argv(target, "--month", "2026-03"))
    assert code != 0, "a failed enumeration reported success"
    said = capsys.readouterr()
    assert "slice" in said.err.lower()
    assert "not an empty range" in said.err.lower()


def test_genuinely_nothing_to_do_is_still_a_clean_exit(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(collect, "runs_ending_in", lambda *a, **k: ([], 0))
    target = tmp_path / "arch"
    target.mkdir()
    assert cli.main(_argv(target, "--month", "2026-03")) == 0
    assert "nothing due" in capsys.readouterr().out


def test_collect_can_give_a_dense_week_longer_without_widening_it(tmp_path, monkeypatch,
                                                                 capsys):
    seen = []

    def capture(user, began, ended, partitions, timeout, *a, **k):
        seen.append((ended - began, timeout))
        return []

    monkeypatch.setattr(collect, "user_runs", capture)
    target = tmp_path / "arch"
    target.mkdir()
    assert cli.main(_argv(target, "--month", "2026-08", "--sacct-timeout", "400", "--dry-run")) == 0
    assert seen, "no enumeration was attempted"
    assert all(t == 400 for _w, t in seen), "the timeout did not reach sacct"
    assert max(w for w, _t in seen) <= collect.SACCT_SLICE_SECONDS, (
        "a longer timeout widened the query")


def test_the_sacct_timeout_does_NOT_become_the_prometheus_timeout(tmp_path, monkeypatch,
                                                                 capsys):
    http = []
    monkeypatch.setattr(collect, "runs_ending_in",
                        lambda began, ended, *a, **k: ([_Run(1, AUGUST, AUGUST + 3600)], 0))
    monkeypatch.setattr(collect, "fetch_run", lambda *a, **k: None)
    monkeypatch.setattr("sgpu.scope.prometheus.client_from_config",
                        lambda cfg, timeout: http.append(timeout) or types.SimpleNamespace(
                            sampling_period=60,
                            query=lambda query, at, timeout: http.append(timeout) or []))
    target = tmp_path / "arch"
    target.mkdir()
    assert cli.main(_argv(target, "--month", "2026-08", "--sacct-timeout", "400")) == 0
    assert len(http) == 2, "no prometheus client was built, or the run was never asked about"
    assert all(t != 400 for t in http), "the sacct timeout leaked into the HTTP client"


def _shard_with(path, jobid_raw=41, run_start=AUGUST, qos="", account="old"):
    from sgpu.scope import store as ss
    with closing(ss.connect(str(path))) as db, db:
        ss.pin_grid(db, 7200, 60, "")
        ss.write_run(db, cluster="", step=60, job=ss.Job(
            jobid_raw=jobid_raw, run_start=run_start, jobid=str(jobid_raw),
            state="COMPLETED", partition="kempner", user="alice", account=account,
            qos=qos, gpu_model="H200", gpus_alloc=1, nodes=1,
            started_at=run_start, ended_at=run_start + 600, elapsed_s=600))
    return path


def test_refresh_never_asks_sacct_for_more_than_a_week(tmp_path, monkeypatch, capsys):
    spans = []

    def capture(user, began, ended, *a, **k):
        spans.append(ended - began)
        return []

    monkeypatch.setattr(collect, "user_runs", capture)
    into = tmp_path / "arch"
    into.mkdir()
    _shard_with(into / "series-2026-08.sqlite3")
    assert cli.main(["refresh-identity", "--month", "2026-08", "--store", str(into)]) == 0
    assert spans, "no sacct call was made"
    assert max(spans) <= collect.SACCT_SLICE_SECONDS, (
        "asked for %.1f days at once" % (max(spans) / 86400))


def test_refresh_fills_a_blank_qos_from_sacct(tmp_path, monkeypatch, capsys):
    into = tmp_path / "arch"
    into.mkdir()
    shard = _shard_with(into / "series-2026-08.sqlite3", qos="", account="old")
    monkeypatch.setattr(collect, "user_runs", lambda *a, **k: [
        _Run(41, AUGUST, AUGUST + 600)])
    assert cli.main(["refresh-identity", "--month", "2026-08", "--store", str(into)]) == 0
    with closing(store.connect(str(shard), read_only=True)) as db, db:
        row = db.execute("SELECT account, qos FROM archived_jobs").fetchone()
    assert tuple(row) == ("kempner_lab", "normal")


def test_refresh_touches_no_metric_and_no_collected_marker(tmp_path, monkeypatch, capsys):
    into = tmp_path / "arch"
    into.mkdir()
    shard = _shard_with(into / "series-2026-08.sqlite3")
    with closing(store.connect(str(shard), read_only=True)) as db, db:
        before = db.execute("SELECT collected_at FROM archived_jobs").fetchone()[0]
        frags = db.execute("SELECT COUNT(*) FROM gpu_scrapes").fetchone()[0]
    monkeypatch.setattr(collect, "user_runs", lambda *a, **k: [_Run(41, AUGUST, AUGUST + 600)])
    assert cli.main(["refresh-identity", "--month", "2026-08", "--store", str(into)]) == 0
    with closing(store.connect(str(shard), read_only=True)) as db, db:
        after = db.execute("SELECT collected_at FROM archived_jobs").fetchone()[0]
        assert db.execute("SELECT COUNT(*) FROM gpu_scrapes").fetchone()[0] == frags
    assert after == before, "refresh rewrote the collected marker"


def test_refresh_does_not_invent_rows_for_runs_the_archive_never_collected(tmp_path,
                                                                          monkeypatch, capsys):
    into = tmp_path / "arch"
    into.mkdir()
    shard = _shard_with(into / "series-2026-08.sqlite3", jobid_raw=41)
    monkeypatch.setattr(collect, "user_runs", lambda *a, **k: [
        _Run(41, AUGUST, AUGUST + 600), _Run(999, AUGUST, AUGUST + 600)])
    assert cli.main(["refresh-identity", "--month", "2026-08", "--store", str(into)]) == 0
    with closing(store.connect(str(shard), read_only=True)) as db, db:
        ids = {r[0] for r in db.execute("SELECT jobid_raw FROM archived_jobs")}
    assert ids == {41}, "refresh inserted a run the archive had not collected"


def test_refresh_is_safe_to_run_twice(tmp_path, monkeypatch, capsys):
    into = tmp_path / "arch"
    into.mkdir()
    shard = _shard_with(into / "series-2026-08.sqlite3")
    monkeypatch.setattr(collect, "user_runs", lambda *a, **k: [_Run(41, AUGUST, AUGUST + 600)])
    assert cli.main(["refresh-identity", "--month", "2026-08", "--store", str(into)]) == 0
    assert cli.main(["refresh-identity", "--month", "2026-08", "--store", str(into)]) == 0
    with closing(store.connect(str(shard), read_only=True)) as db, db:
        assert db.execute("SELECT COUNT(*) FROM archived_jobs").fetchone()[0] == 1


def test_refresh_can_be_asked_what_it_would_change(tmp_path, monkeypatch, capsys):
    into = tmp_path / "arch"
    into.mkdir()
    shard = _shard_with(into / "series-2026-08.sqlite3", qos="")
    monkeypatch.setattr(collect, "user_runs", lambda *a, **k: [_Run(41, AUGUST, AUGUST + 600)])
    assert cli.main(["refresh-identity", "--month", "2026-08", "--store", str(into),
                     "--dry-run"]) == 0
    with closing(store.connect(str(shard), read_only=True)) as db, db:
        assert db.execute("SELECT qos FROM archived_jobs").fetchone()[0] == ""
    assert "would" in capsys.readouterr().out.lower()


def test_refresh_fills_the_queue_wait_on_runs_already_archived(tmp_path, monkeypatch, capsys):
    into = tmp_path / "arch"
    into.mkdir()
    shard = _shard_with(into / "series-2026-08.sqlite3")
    monkeypatch.setattr(collect, "user_runs", lambda *a, **k: [_Run(41, AUGUST, AUGUST + 600)])
    assert cli.main(["refresh-identity", "--month", "2026-08", "--store", str(into)]) == 0
    with closing(store.connect(str(shard), read_only=True)) as db, db:
        row = db.execute(
            "SELECT submitted_at, eligible_at FROM archived_jobs").fetchone()
    assert tuple(row) == (AUGUST - 3600, AUGUST - 1800)


def test_a_second_refresh_reports_the_integer_columns_as_current(tmp_path, monkeypatch, capsys):
    into = tmp_path / "arch"
    into.mkdir()
    _shard_with(into / "series-2026-08.sqlite3")
    monkeypatch.setattr(collect, "user_runs", lambda *a, **k: [_Run(41, AUGUST, AUGUST + 600)])
    assert cli.main(["refresh-identity", "--month", "2026-08", "--store", str(into)]) == 0
    capsys.readouterr()
    assert cli.main(["refresh-identity", "--month", "2026-08", "--store", str(into)]) == 0
    out = capsys.readouterr().out
    assert "updated 0 of 1" in out, out
    assert "1 already current" in out, out


def test_a_run_with_no_eligible_time_is_left_null_rather_than_zeroed(tmp_path, monkeypatch,
                                                                    capsys):
    into = tmp_path / "arch"
    into.mkdir()
    shard = _shard_with(into / "series-2026-08.sqlite3")
    run = _Run(41, AUGUST, AUGUST + 600)
    run.submitted = run.eligible = None
    monkeypatch.setattr(collect, "user_runs", lambda *a, **k: [run])
    assert cli.main(["refresh-identity", "--month", "2026-08", "--store", str(into)]) == 0
    with closing(store.connect(str(shard), read_only=True)) as db, db:
        row = db.execute(
            "SELECT submitted_at, eligible_at FROM archived_jobs").fetchone()
    assert tuple(row) == (None, None)


def test_a_dense_week_can_be_given_longer_without_widening_the_query(tmp_path, monkeypatch,
                                                                     capsys):
    seen = []

    def capture(user, began, ended, partitions, timeout, *a, **k):
        seen.append((ended - began, timeout))
        return []

    monkeypatch.setattr(collect, "user_runs", capture)
    into = tmp_path / "arch"
    into.mkdir()
    _shard_with(into / "series-2026-08.sqlite3")
    assert cli.main(["refresh-identity", "--month", "2026-08", "--store", str(into),
                     "--sacct-timeout", "400"]) == 0
    assert seen, "no sacct call was made"
    widths = [w for w, _t in seen]
    assert max(widths) <= collect.SACCT_SLICE_SECONDS, "a longer timeout widened the query"
    assert all(t == 400 for _w, t in seen), "the timeout did not reach sacct"


def test_a_timeout_of_zero_means_no_cap_rather_than_no_time(tmp_path, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(
        collect, "user_runs",
        lambda user, began, ended, partitions, timeout, *a, **k: seen.append(timeout) or [])
    into = tmp_path / "arch"
    into.mkdir()
    _shard_with(into / "series-2026-08.sqlite3")
    assert cli.main(["refresh-identity", "--month", "2026-08", "--store", str(into),
                     "--sacct-timeout", "0"]) == 0
    assert seen and all(t is None for t in seen), "0 was passed as a zero-second deadline"


def test_every_refreshable_column_exists_and_names_an_attribute_a_record_has(tmp_path):
    from sgpu.scope import store as ss
    with closing(ss.connect(ss.MEMORY)) as db, db:
        columns = {r[1] for r in db.execute("PRAGMA table_info(archived_jobs)")}
    record = _Run(1, AUGUST, AUGUST + 600)
    for column, attribute, _coerce in cli._REFRESHABLE:
        assert column in columns, "refresh writes archived_jobs.%s, which does not exist" % column
        assert hasattr(record, attribute), (
            "refresh reads JobRecord.%s, which a record does not carry" % attribute)


def _archive(tmp_path, ages):
    import time as _t

    from sgpu.scope import store as ss
    root = tmp_path / "arch"
    root.mkdir()
    for name, age in ages.items():
        p = root / name
        with closing(ss.connect(str(p))) as db, db:
            ss.pin_grid(db, 7200, 60, "")
            for i in range(1, 6):
                ss.write_run(db, cluster="", step=60, job=ss.Job(
                    jobid_raw=i, run_start=1_000_000 + i, jobid=str(i), state="COMPLETED",
                    partition="kempner", user="alice", gpus_alloc=1, nodes=1,
                    started_at=1_000_000 + i, ended_at=1_000_600 + i, elapsed_s=600))
        if age:
            when = _t.time() - age
            os.utime(str(p), (when, when))
    return root


def test_a_quiescent_shard_is_byte_copied_and_a_live_one_is_not(tmp_path, capsys):
    root = _archive(tmp_path, {"series-2026-01.sqlite3": 48 * 3600,
                               "series-2026-08.sqlite3": 0})
    assert cli.main(["backup", "--store", str(root)]) == 0
    out = capsys.readouterr().out
    assert "series-2026-01.sqlite3   copied (quiescent, byte copy)" in out, out
    assert "series-2026-08.sqlite3   copied (live, backup API)" in out, out


def test_the_route_is_decided_by_mtime_not_by_the_calendar(tmp_path, capsys):
    root = _archive(tmp_path, {"series-2026-01.sqlite3": 0})
    assert cli.main(["backup", "--store", str(root)]) == 0
    assert "live, backup API" in capsys.readouterr().out, (
        "an old month being written was byte-copied anyway")


def test_a_copy_lands_outside_the_shard_name_pattern(tmp_path, capsys):
    from sgpu.scope import store as ss
    root = _archive(tmp_path, {"series-2026-01.sqlite3": 48 * 3600})
    assert cli.main(["backup", "--store", str(root)]) == 0
    assert (root / cli.BACKUP_DIR / "series-2026-01.sqlite3").exists()
    assert [s.name for s in ss.shards_in(str(root))] == ["series-2026-01.sqlite3"]


def test_a_current_copy_is_skipped_and_all_forces_it(tmp_path, capsys):
    root = _archive(tmp_path, {"series-2026-01.sqlite3": 48 * 3600})
    assert cli.main(["backup", "--store", str(root)]) == 0
    capsys.readouterr()
    assert cli.main(["backup", "--store", str(root)]) == 0
    assert "up to date, touched" in capsys.readouterr().out
    assert cli.main(["backup", "--store", str(root), "--all"]) == 0
    assert "copied" in capsys.readouterr().out


def test_a_skipped_copy_has_its_date_moved_forward_without_moving_its_bytes(tmp_path, capsys):
    import time as _t
    root = _archive(tmp_path, {"series-2026-01.sqlite3": 90 * 86400})
    assert cli.main(["backup", "--store", str(root)]) == 0
    copy = root / cli.BACKUP_DIR / "series-2026-01.sqlite3"
    froze = _t.time() - 60 * 86400
    os.utime(str(copy), (froze, froze))
    was = copy.stat()
    capsys.readouterr()

    assert cli.main(["backup", "--store", str(root)]) == 0
    out = capsys.readouterr().out
    assert "up to date, touched" in out, out
    now = copy.stat()
    assert now.st_mtime > was.st_mtime + 59 * 86400, "the purge clock did not move"
    assert now.st_size == was.st_size
    assert now.st_ino == was.st_ino, "the file was rewritten, not touched"


def test_touch_only_moves_every_date_and_copies_nothing(tmp_path, capsys):
    import time as _t
    root = _archive(tmp_path, {"series-2026-01.sqlite3": 90 * 86400,
                               "series-2026-02.sqlite3": 90 * 86400})
    assert cli.main(["backup", "--store", str(root)]) == 0
    copies = sorted((root / cli.BACKUP_DIR).glob("*.sqlite3"))
    assert len(copies) == 2
    froze = _t.time() - 60 * 86400
    for one in copies:
        os.utime(str(one), (froze, froze))
    was = {one.name: one.stat() for one in copies}
    capsys.readouterr()

    assert cli.main(["backup", "--store", str(root), "--touch-only"]) == 0
    out = capsys.readouterr().out
    assert "date(s) moved forward" in out, out
    assert "copied" not in out, "a touch-only pass copied something: %s" % out
    for one in copies:
        now = one.stat()
        assert now.st_mtime > was[one.name].st_mtime + 59 * 86400, one.name
        assert now.st_ino == was[one.name].st_ino, "%s was rewritten" % one.name
        assert now.st_size == was[one.name].st_size


def test_touch_only_works_when_the_archive_itself_cannot_be_read(tmp_path, capsys):
    root = _archive(tmp_path, {"series-2026-01.sqlite3": 90 * 86400})
    assert cli.main(["backup", "--store", str(root)]) == 0
    copy = root / cli.BACKUP_DIR / "series-2026-01.sqlite3"
    os.unlink(str(root / "series-2026-01.sqlite3"))
    before = copy.stat().st_mtime
    os.utime(str(copy), (before - 60 * 86400, before - 60 * 86400))
    capsys.readouterr()

    assert cli.main(["backup", "--store", str(root), "--touch-only"]) == 0
    assert "series-2026-01.sqlite3   touched" in capsys.readouterr().out
    assert copy.stat().st_mtime > before - 86400, "the copy aged out while the archive was down"


def test_touch_only_under_dry_run_moves_nothing(tmp_path, capsys):
    import time as _t
    root = _archive(tmp_path, {"series-2026-01.sqlite3": 90 * 86400})
    assert cli.main(["backup", "--store", str(root)]) == 0
    copy = root / cli.BACKUP_DIR / "series-2026-01.sqlite3"
    froze = _t.time() - 60 * 86400
    os.utime(str(copy), (froze, froze))
    before = copy.stat().st_mtime
    capsys.readouterr()

    assert cli.main(["backup", "--store", str(root), "--touch-only", "--dry-run"]) == 0
    assert "would touch" in capsys.readouterr().out
    assert copy.stat().st_mtime == before, "--dry-run touched the copy"


def test_a_dry_run_moves_no_dates(tmp_path, capsys):
    import time as _t
    root = _archive(tmp_path, {"series-2026-01.sqlite3": 90 * 86400})
    assert cli.main(["backup", "--store", str(root)]) == 0
    copy = root / cli.BACKUP_DIR / "series-2026-01.sqlite3"
    froze = _t.time() - 60 * 86400
    os.utime(str(copy), (froze, froze))
    before = copy.stat().st_mtime
    capsys.readouterr()

    assert cli.main(["backup", "--store", str(root), "--dry-run"]) == 0
    assert "up to date, skipped" in capsys.readouterr().out
    assert copy.stat().st_mtime == before, "--dry-run touched the copy"


def test_a_shard_written_during_a_byte_copy_is_refused(tmp_path, monkeypatch):
    root = _archive(tmp_path, {"series-2026-01.sqlite3": 48 * 3600})
    src = str(root / "series-2026-01.sqlite3")
    out = tmp_path / "out"
    out.mkdir()
    dst = str(out / "series-2026-01.sqlite3")
    real = os.fsync

    def written_meanwhile(handle):
        os.utime(src, None)
        real(handle)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", written_meanwhile)
        with pytest.raises(ScopeError) as caught:
            _sqlitecopy.replace_verified(src, dst, True, True)
    assert "written while it was being copied" in str(caught.value)
    assert os.listdir(str(out)) == [], "a copy of a moving file, or its staging file, was kept"


def test_a_copy_is_verified_rather_than_assumed(tmp_path):
    import shutil
    root = _archive(tmp_path, {"series-2026-01.sqlite3": 48 * 3600})
    good = str(root / "series-2026-01.sqlite3")
    assert _sqlitecopy.checks_out(good, 5, True)[0]
    assert not _sqlitecopy.checks_out(good, 99, True)[0], "a row-count mismatch passed"

    torn = str(tmp_path / "torn.sqlite3")
    shutil.copy(good, torn)
    with open(torn, "r+b") as fobj:
        fobj.truncate(4096)
    assert not _sqlitecopy.checks_out(torn, 5, True)[0], "a torn copy passed"

    junk = str(tmp_path / "junk.sqlite3")
    with open(junk, "wb") as fobj:
        fobj.write(b"not a database")
    assert not _sqlitecopy.checks_out(junk, 5, True)[0], "a non-database passed"


def test_an_empty_archive_says_so_rather_than_succeeding(tmp_path, capsys):
    root = tmp_path / "arch"
    root.mkdir()
    assert cli.main(["backup", "--store", str(root)]) == 1
    assert "holds no shards" in capsys.readouterr().err


def test_a_dry_run_copies_nothing(tmp_path, capsys):
    root = _archive(tmp_path, {"series-2026-01.sqlite3": 48 * 3600})
    assert cli.main(["backup", "--store", str(root), "--dry-run"]) == 0
    assert "would copy" in capsys.readouterr().out
    assert not (root / cli.BACKUP_DIR).exists(), "a dry run created the backup directory"


class _Loc:
    def __init__(self, path, access="read-write"):
        self.path, self.access = path, access

    @property
    def writable(self):
        return self.access in ("write", "read-write")


class _Cfg:
    def __init__(self, *locations):
        self.store = type("S", (), {
            "location": tuple(locations),
            "path": tuple(ln.path for ln in locations
                          if ln.access in ("read", "read-write")),
            "nolock": True, "timeout": 5})()


class _Args:
    def __init__(self, store=None):
        self.store = store


class _Chosen:
    collect_to = ""


def test_a_read_only_location_is_refused_as_a_write_target(tmp_path):
    store_dir, backup = str(tmp_path / "store"), str(tmp_path / "backup")
    cfg = _Cfg(_Loc(store_dir), _Loc(backup, "read"))
    with pytest.raises(ScopeError) as exc:
        cli._target(_Args(backup), _Chosen(), cfg)
    message = str(exc.value)
    assert "read" in message and "collect_to" in message


def test_the_read_write_location_is_accepted(tmp_path):
    store_dir, backup = str(tmp_path / "store"), str(tmp_path / "backup")
    cfg = _Cfg(_Loc(store_dir), _Loc(backup, "read"))
    assert cli._target(_Args(store_dir), _Chosen(), cfg) == store_dir


def test_a_site_with_no_locations_configured_is_unaffected():
    assert cli._target(_Args("/anywhere"), _Chosen(), None) == "/anywhere"
    assert cli._target(_Args("/anywhere"), _Chosen(), _Cfg()) == "/anywhere"


def test_a_cross_filesystem_copy_snapshots_beside_the_SOURCE(tmp_path, monkeypatch):
    src = tmp_path / "series-2026-08.sqlite3"
    _shard_with(src)
    far = tmp_path / "elsewhere"
    far.mkdir()
    dst = far / "series-2026-08.sqlite3"

    monkeypatch.setattr(_sqlitecopy, "same_filesystem", lambda a, b: False)
    taken = []
    real = _sqlitecopy.snapshot
    monkeypatch.setattr(_sqlitecopy, "snapshot", lambda s, into, nolock, timeout: (
        taken.append(into) or real(s, into, nolock, timeout)))

    _sqlitecopy.replace_verified(str(src), str(dst), True, False)

    assert len(taken) == 1, taken
    assert os.path.dirname(taken[0]) == str(tmp_path), "the snapshot crossed the boundary"
    assert os.path.basename(taken[0]).startswith(".series-2026-08.sqlite3."), taken
    assert taken[0].endswith(_sqlitecopy.SNAPSHOT_SUFFIX), taken
    assert not os.path.exists(taken[0]), "the staged snapshot was left behind"
    assert os.listdir(str(far)) == ["series-2026-08.sqlite3"], "a staging file was left behind"
    good, why = _sqlitecopy.checks_out(str(dst), 1, True)
    assert good, why


def test_a_same_filesystem_copy_snapshots_into_a_staging_file_beside_the_copy(
        tmp_path, monkeypatch):
    src = tmp_path / "series-2026-08.sqlite3"
    _shard_with(src)
    dst = tmp_path / "copy.sqlite3"
    taken = []
    real = _sqlitecopy.snapshot
    monkeypatch.setattr(_sqlitecopy, "snapshot", lambda s, into, nolock, timeout: (
        taken.append(into) or real(s, into, nolock, timeout)))

    _sqlitecopy.replace_verified(str(src), str(dst), True, False)
    assert len(taken) == 1, taken
    assert os.path.dirname(taken[0]) == str(tmp_path)
    assert os.path.basename(taken[0]).startswith(".copy.sqlite3."), taken
    assert taken[0].endswith(_sqlitecopy.STAGING_SUFFIX), taken
    assert not os.path.exists(taken[0])
    assert os.path.exists(dst)


def test_an_unanswerable_stat_is_treated_as_a_different_filesystem(tmp_path):
    assert _sqlitecopy.same_filesystem(str(tmp_path), str(tmp_path / "x")) is True
    assert _sqlitecopy.same_filesystem("/does/not/exist", str(tmp_path / "x")) is False


def test_status_reports_the_write_target_not_every_copy(tmp_path, capsys, monkeypatch):
    primary = tmp_path / "primary"
    replica = tmp_path / "replica"
    primary.mkdir()
    replica.mkdir()
    _shard_with(primary / "series-2026-08.sqlite3")
    _shard_with(replica / "series-2026-08.sqlite3")

    cfg = _Cfg(_Loc(str(primary)), _Loc(str(replica), "read"))
    monkeypatch.setattr(cli.settings, "default_store_path", lambda: str(primary))

    class Args:
        store = None
        every_location = False
    chosen = type("C", (), {"collect_to": str(primary)})()

    assert cli._status(Args(), cfg, chosen) == 0
    seen = capsys.readouterr().out
    assert str(primary) in seen
    assert str(replica) not in seen, "the copy was inspected without being asked for"

    Args.every_location = True
    assert cli._status(Args(), cfg, chosen) == 0
    seen = capsys.readouterr().out
    assert str(primary) in seen and str(replica) in seen


def test_a_jobs_repair_needs_a_month_and_an_out_file(tmp_path, capsys):
    jobs = tmp_path / "jobs.txt"
    jobs.write_text("41\n")
    assert cli.main(_argv(tmp_path, "--jobs", str(jobs), "--out", str(tmp_path / "p"))) == 2
    assert cli.main(_argv(tmp_path, "--jobs", str(jobs), "--month", "2026-08")) == 2


def test_a_jobs_repair_collects_the_listed_runs_of_the_month_and_marks_no_window(
        tmp_path, stub_fetch, monkeypatch, capsys):
    asked = []

    def runs_of(jobids, timeout, **_kw):
        asked.extend(jobids)
        return [_Run(41, AUGUST, AUGUST + 7200), _Run(41, AUGUST - 90000, AUGUST - 86400),
                _Run(42, AUGUST + 3600, AUGUST + 9000)]

    monkeypatch.setattr(collect, "runs_of_jobs", runs_of)
    monkeypatch.setattr(collect, "runs_ending_in",
                        lambda *a, **k: pytest.fail("a repair must not enumerate a range"))
    _floor(monkeypatch, "0s")
    jobs = tmp_path / "jobs.txt"
    jobs.write_text("41  # extra cards\n\n42\n")
    part = tmp_path / "parts" / "01-2026-08-1.sqlite3"
    assert cli.main(_argv(tmp_path, "--jobs", str(jobs), "--month", "2026-08",
                          "--out", str(part))) == 0
    assert asked == ["41", "42"]
    assert sorted(stub_fetch) == [41, 42], "the July placement was collected into August"
    with closing(store.connect(str(part), read_only=True)) as db, db:
        assert db.execute("SELECT COUNT(*) FROM scrape_windows").fetchone()[0] == 0


def test_a_jobs_repair_with_a_record_sacct_cannot_read_names_it_and_exits_1(
        tmp_path, stub_fetch, monkeypatch, capsys):
    def runs_of(jobids, timeout, unreadable=None):
        unreadable.append("the sacct record of job 42 has 20 fields, not 19")
        return [_Run(41, AUGUST, AUGUST + 7200)]

    monkeypatch.setattr(collect, "runs_of_jobs", runs_of)
    _floor(monkeypatch, "0s")
    jobs = tmp_path / "jobs.txt"
    jobs.write_text("41\n42\n")
    part = tmp_path / "parts" / "01-2026-08-1.sqlite3"
    assert cli.main(_argv(tmp_path, "--jobs", str(jobs), "--month", "2026-08",
                          "--out", str(part))) == 1
    assert stub_fetch == [41], "the readable run was not collected"
    err = capsys.readouterr().err
    assert "1 sacct record(s) could not be read and are left out: the sacct record of job 42" in err


def test_runs_of_jobs_asks_every_placement_without_a_state_filter(monkeypatch):
    fields = collect.slurm.FETCH_FIELDS.split(",")
    calls = []

    def row(raw, state, start, end):
        values = dict.fromkeys(fields, "")
        values.update(JobID=raw, State=state, JobName="j", Elapsed="01:00:00", NNodes="1",
                      AllocTRES="gres/gpu=1", Start=start, End=end, JobIDRaw=raw,
                      Cluster="odyssey", User="alice", NodeList="n1")
        return collect.slurm.FETCH_DELIMITER.join(values.values())

    def capture(cmd, timeout, what, **kw):
        calls.append(cmd)
        ids = cmd[cmd.index("-j") + 1].split(",")
        return "\n".join(
            [row(i, "REQUEUED", "2026-08-02T00:00:00", "2026-08-02T01:00:00") for i in ids]
            + [row(i, "COMPLETED", "2026-08-02T02:00:00", "2026-08-02T03:00:00") for i in ids]
            + [row(i, "PENDING", "Unknown", "Unknown") for i in ids])

    monkeypatch.setattr(collect.slurm, "run_capture", capture)
    monkeypatch.setattr(collect, "JOBS_PER_SACCT", 2)
    runs = collect.runs_of_jobs(["1", "2", "3", "1"], None)
    assert all("-s" not in cmd and "-D" in cmd for cmd in calls)
    assert [cmd[cmd.index("-j") + 1] for cmd in calls] == ["1,2", "3"]
    assert sorted((r.jobid_raw, r.state) for r in runs) == [
        (i, s) for i in ("1", "2", "3") for s in ("COMPLETED", "REQUEUED")]
