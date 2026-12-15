import contextlib
import fcntl
import itertools
import os
import pathlib
import types

import pytest

from sgpu import _lockprobe
from sgpu.scope import store
from sgpu.scope.errors import ScopeError
from sgpu.store import cli, collect
from tests.destinations import locked_directory

AUGUST = 1_785_542_400

MARCH = 1_772_323_200


class _Run:
    def __init__(self, raw, start, end):
        self.jobid, self.jobid_raw = str(raw), raw
        self.start, self.end, self.duration = start, end, end - start
        self.gpus, self.unfinished = 1, False
        self.state, self.partition, self.user = "COMPLETED", "kempner", "alice"
        self.account, self.qos, self.gpu_model, self.nodes = "lab", "normal", "H200", "1"
        self.submitted, self.eligible = start - 3600, start - 1800
        self.timelimit, self.timelimit_s = "1-00:00:00", 86400
        self.cpus, self.mem_bytes = 16, 64 * 1024 ** 3
        self.stats = {}


@pytest.fixture
def slurm(monkeypatch):
    """sinfo and sacct knowing one August run, a count of failed sacct slices, and an endpoint."""
    known = {"runs": [_Run(41, AUGUST, AUGUST + 7200)], "failures": 0}
    monkeypatch.setattr(collect, "known_partitions", lambda timeout: ["kempner"])
    monkeypatch.setattr(collect, "runs_ending_in",
                        lambda began, ended, partitions, timeout, report_failures=False: (
                            [r for r in known["runs"] if began <= r.end <= ended],
                            known["failures"]))
    monkeypatch.setattr(collect, "fetch_run",
                        lambda client, record, *a: collect.RunData(
                            job=collect.job_of(record), cards=[], nodes=[], fragments=[],
                            figures=[], step=60))
    monkeypatch.setattr("sgpu.scope.prometheus.client_from_config",
                        lambda cfg, timeout: types.SimpleNamespace(sampling_period=60))
    return known


def _layout(tmp_path):
    arch, parts = tmp_path / "arch", tmp_path / "parts"
    arch.mkdir()
    parts.mkdir()
    return arch, parts / "01-2026-08-1.sqlite3"


def _collect(arch, part, *extra):
    return ["collect", "--store", str(arch), "--month", "2026-08", "--out", str(part), *extra]


def _marker(part):
    return pathlib.Path(os.path.realpath(part) + cli.DONE_SUFFIX)


def _hold(part):
    """A collect's hold on the part's own lock, taken the way `collect --out` takes it."""
    handle = open(os.path.realpath(part) + cli.OUT_LOCK_SUFFIX, "a+")
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle


def test_a_pass_that_finishes_marks_its_part_before_it_gives_the_lock_back(
        tmp_path, slurm, monkeypatch, capsys):
    arch, part = _layout(tmp_path)
    seen = []
    release = cli._release_locks

    def releasing():
        seen.append(_marker(part).exists())
        release()

    monkeypatch.setattr(cli, "_release_locks", releasing)
    assert cli.main(_collect(arch, part)) == 0
    assert seen == [True], "the part was not marked finished while its lock was still held"


def test_a_pass_that_cannot_withdraw_the_marker_writes_nothing(tmp_path, slurm, capsys):
    arch, part = _layout(tmp_path)
    _marker(part).mkdir()
    assert cli.main(_collect(arch, part)) == 2
    assert "cannot withdraw the finished marker" in capsys.readouterr().err
    assert not part.exists(), "a collect wrote a part it could not unmark"


def test_a_pass_that_cannot_write_the_marker_fails(tmp_path, slurm, monkeypatch, capsys):
    arch, part = _layout(tmp_path)

    def refusing(path, *args, **kwargs):
        if str(path).endswith(cli.DONE_SUFFIX):
            raise PermissionError(13, "Permission denied", str(path))
        return open(path, *args, **kwargs)

    monkeypatch.setattr(cli, "open", refusing, raising=False)
    assert cli.main(_collect(arch, part)) == 1
    assert "cannot mark %s finished" % os.path.realpath(part) in capsys.readouterr().err
    assert not _marker(part).exists()


def _unfinished(how, known, monkeypatch) -> list:
    if how == "failed":
        known["failures"] = 1
        return []
    if how == "stopped":
        ticks = itertools.chain([0.0], itertools.repeat(1e9))
        monkeypatch.setattr("time.monotonic", lambda: next(ticks))
        return ["--for", "1h"]

    def broken(*a, **k):
        raise ScopeError("sacct did not answer")

    monkeypatch.setattr(collect, "runs_ending_in", broken)
    return []


@pytest.mark.parametrize("how, status", [("failed", 1), ("stopped", cli.STOPPED_EARLY),
                                         ("raised", 2)])
def test_a_later_pass_that_does_not_finish_leaves_the_part_unmarked(
        how, status, tmp_path, slurm, monkeypatch, capsys):
    arch, part = _layout(tmp_path)
    assert cli.main(_collect(arch, part)) == 0
    _marker(part).touch()
    assert cli.main(_collect(arch, part, *_unfinished(how, slurm, monkeypatch))) == status
    assert not _marker(part).exists(), "a pass that did not finish left its part marked finished"


def _part(path, jobid_raw):
    ended = MARCH + 3600
    with contextlib.closing(store.connect(str(path))) as db, db:
        store.pin_grid(db, 7200, 60, "")
        store.write_run(
            db, cluster="", step=60,
            job=store.Job(jobid_raw=jobid_raw, run_start=ended - 600, jobid=str(jobid_raw),
                          state="COMPLETED", partition="kempner", user="alice",
                          gpus_alloc=1, nodes=1, started_at=ended - 600, ended_at=ended,
                          elapsed_s=600))
    _marker(path).write_text("")
    return path


def _dirs(tmp_path):
    parts, into = tmp_path / "parts", tmp_path / "arch"
    parts.mkdir()
    into.mkdir()
    return parts, into


def _merge(parts, into, *extra):
    return cli.main(["merge", "--parts", str(parts), "--into", str(into), *extra])


@pytest.mark.parametrize("delete", [False, True], ids=["kept", "deleted"])
def test_merge_leaves_a_part_a_collect_holds_marked_or_not_and_never_deletes_it(
        delete, tmp_path, capsys):
    parts, into = _dirs(tmp_path)
    part = _part(parts / "01-2026-03-1.sqlite3", 41)
    holder = _hold(part)
    try:
        assert _merge(parts, into, *(["--delete"] if delete else [])) == 0
    finally:
        holder.close()
    said = capsys.readouterr().out
    assert "01-2026-03-1.sqlite3" in said and "a collect is writing it" in said, said
    assert "0 part(s) folded, 1 in progress, 0 refused" in said, said
    assert part.exists() and _marker(part).exists(), "merge deleted a part a collect holds"
    assert not (into / "series-2026-03.sqlite3").exists(), "merge folded a part a collect holds"


@pytest.mark.parametrize("flag", ["--delete", "--dry-run"])
def test_merge_refuses_a_part_whose_lock_it_cannot_open_and_keeps_it(flag, tmp_path, capsys):
    parts, into = _dirs(tmp_path)
    part = _part(parts / "01-2026-03-1.sqlite3", 41)
    os.mkdir(os.path.realpath(part) + cli.OUT_LOCK_SUFFIX)
    assert _merge(parts, into, flag) == 1
    said = capsys.readouterr()
    assert "01-2026-03-1.sqlite3: cannot take its lock" in said.err, said.err
    assert "0 part(s) folded, 0 in progress, 1 refused" in said.out, said.out
    assert part.exists() and _marker(part).exists()


def _files(parts):
    return {path.name: path.read_bytes() for path in sorted(parts.iterdir())}


def test_a_dry_run_merge_reports_a_part_a_collect_holds_and_changes_nothing(tmp_path, capsys):
    parts, into = _dirs(tmp_path)
    part = _part(parts / "01-2026-03-1.sqlite3", 41)
    holder = _hold(part)
    before = _files(parts)
    try:
        assert _merge(parts, into, "--dry-run") == 0
    finally:
        holder.close()
    said = capsys.readouterr().out
    assert "a collect is writing it, left for next time" in said, said
    assert "-> series-2026-03.sqlite3" not in said, "the dry run would fold a part a collect holds"
    assert "0 part(s) folded, 1 in progress, 0 refused" in said, said
    assert _files(parts) == before and list(into.iterdir()) == []


def test_a_dry_run_merge_refuses_a_lock_service_that_does_not_answer_without_changes(
        tmp_path, monkeypatch, capsys):
    parts, into = _dirs(tmp_path)
    part = _part(parts / "01-2026-03-1.sqlite3", 41)
    _hold(part).close()
    before = _files(parts)
    monkeypatch.setenv("SGPU_LOCK_PROBE_SECONDS", "0.5")
    monkeypatch.setattr(_lockprobe, "CHILD_CODE", "import time\ntime.sleep(30)\n")
    monkeypatch.setattr(_lockprobe, "_PASSED", set())
    assert _merge(parts, into, "--dry-run") == 2
    assert "did not answer in 0.5 s, so nothing was opened or written" in capsys.readouterr().err
    assert _files(parts) == before and list(into.iterdir()) == []


@pytest.mark.parametrize("lock_file", [False, True], ids=["no-lock-file", "free-lock-file"])
def test_a_dry_run_merge_plans_a_part_no_collect_holds_and_creates_nothing(
        lock_file, tmp_path, capsys):
    parts, into = _dirs(tmp_path)
    part = _part(parts / "01-2026-03-1.sqlite3", 41)
    if lock_file:
        _hold(part).close()
    before = _files(parts)
    assert _merge(parts, into, "--dry-run") == 0
    said = capsys.readouterr().out
    assert "-> series-2026-03.sqlite3" in said, said
    assert "0 part(s) folded, 0 in progress, 0 refused" in said, said
    assert _files(parts) == before, "a dry run created, removed or changed a file in the parts"
    assert list(into.iterdir()) == []
    _hold(part).close()


@pytest.mark.parametrize("delete", [False, True], ids=["kept", "deleted"])
def test_merge_folds_a_finished_part_no_collect_holds_and_gives_its_lock_back(
        delete, tmp_path, capsys):
    parts, into = _dirs(tmp_path)
    part = _part(parts / "01-2026-03-1.sqlite3", 41)
    assert _merge(parts, into, *(["--delete"] if delete else [])) == 0
    assert "1 part(s) folded, 0 in progress, 0 refused" in capsys.readouterr().out
    with contextlib.closing(store.connect(str(into / "series-2026-03.sqlite3"),
                                          read_only=True)) as db:
        assert [r[0] for r in db.execute("SELECT jobid_raw FROM archived_jobs")] == [41]
    assert part.exists() is not delete
    assert _marker(part).exists() is not delete
    _hold(part).close()


def test_a_part_a_finished_pass_wrote_is_folded_with_no_marker_made_by_hand(
        tmp_path, slurm, capsys):
    arch, part = _layout(tmp_path)
    assert cli.main(_collect(arch, part)) == 0
    assert _merge(part.parent, arch, "--delete") == 0
    assert "1 part(s) folded" in capsys.readouterr().out
    assert not part.exists() and not _marker(part).exists()


def test_a_directory_given_as_the_part_is_refused_as_a_directory(tmp_path, slurm, capsys):
    arch, part = _layout(tmp_path)
    assert cli.main(_collect(arch, part.parent)) == 2
    err = capsys.readouterr().err
    assert ("sgpu store: error: --out %s is a directory. --out names the part file itself, a "
            "new file in that directory or another." % part.parent) in err
    assert "hard links" not in err
    assert list(part.parent.iterdir()) == []


def test_a_part_in_a_missing_directory_is_written_there(tmp_path, slurm, capsys):
    arch, part = _layout(tmp_path)
    deeper = part.parent / "absent" / "deeper" / part.name
    assert cli.main(_collect(arch, deeper)) == 0
    assert deeper.exists() and _marker(deeper).exists()


def test_a_part_in_a_locked_directory_is_refused_without_the_archive_advice(
        tmp_path, slurm, capsys):
    arch, part = _layout(tmp_path)
    locked = locked_directory(tmp_path)
    assert cli.main(_collect(arch, locked / part.name)) == 1
    err = capsys.readouterr().err
    assert ("sgpu store: cannot write %s: the directory exists and is not writable by you"
            % locked) in err
    assert "site's archive" not in err
