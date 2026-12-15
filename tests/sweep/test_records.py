import pytest

from sgpu.sweep import records
from tests.digits import spelled, year_spelled


def test_an_instant_is_shown_without_the_stored_spellings_punctuation():
    shown = records.in_zone("2026-08-22T14:00:47Z", records.resolve_zone("UTC"))
    assert shown == "2026-08-22 14:00:47 UTC"
    assert shown[10] == " " and not records.is_instant(shown)


def test_the_offset_is_actually_applied():
    tokyo = records.in_zone("2026-08-22T14:00:47Z", records.resolve_zone("Asia/Tokyo"))
    assert tokyo.startswith("2026-08-22 23:00:47")


def test_a_zone_that_shifts_the_date_is_the_whole_point():
    shown = records.in_zone("2026-08-22T02:00:35Z", records.resolve_zone("America/New_York"))
    assert shown.startswith("2026-08-21 22:00:35")


@pytest.mark.parametrize("value", ["", "kempner_h100", "2026-08-22", "180m", None, 7,
                                   "2026-08-22T14:00:47", "2026-08-22T14:00:47+00:00"])
def test_anything_that_is_not_the_stored_spelling_passes_through(value):
    assert records.in_zone(value) == value


def test_resolve_zone_treats_empty_and_local_as_this_machine():
    assert records.resolve_zone("") is None
    assert records.resolve_zone("  ") is None
    assert records.resolve_zone("local") is None
    assert records.resolve_zone(None) is None


def test_is_instant_matches_only_what_utcnow_writes():
    assert records.is_instant(records.utcnow())
    for bad in ("2026-08-22T14:00:47", "2026-8-2T14:00:47Z", "2026-08-22 14:00:47 UTC", ""):
        assert not records.is_instant(bad), bad


def test_an_instant_in_digits_other_than_ascii_is_no_instant():
    for text in spelled("2026-08-22T14:00:47Z"):
        assert not records.is_instant(text), ascii(text)


@pytest.mark.parametrize("when", year_spelled("2026-08-22T14:00:47Z"), ids=ascii)
def test_a_time_in_digits_other_than_ascii_has_no_epoch(when):
    assert records.epoch_of(when) is None


def test_writing_a_file_never_touches_the_process_umask(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(records.os, "umask", lambda mask: asked.append(mask) or 0o022)

    path = str(tmp_path / "plain")
    assert records.write_atomic(path, "hello") == path
    assert records.write_atomic(str(tmp_path / "private"), "hello",
                                records.FILE_MODE)
    assert asked == [], "the umask is read at import, not on every write"


def test_a_new_journal_reaches_the_disk_with_every_directory_made_for_it(tmp_path, fsyncs):
    out = tmp_path / "out" / "actions"
    journal = records.Journal(str(out / "kills.jsonl"))
    journal.write({"jobid": "1"})
    assert {one for one in fsyncs if one[0]} == {
        fsyncs.of(tmp_path), fsyncs.of(tmp_path / "out"), fsyncs.of(out)}
    assert fsyncs.of(out / "kills.jsonl", directory=False) in fsyncs
    first = len(fsyncs)
    journal.write({"jobid": "2"})
    journal.close()
    assert fsyncs[first:] == [fsyncs.of(out / "kills.jsonl", directory=False)]


def test_a_journal_in_a_directory_that_exists_forces_that_directory_alone(tmp_path, fsyncs):
    journal = records.Journal(str(tmp_path / "kills.jsonl"))
    journal.write({"jobid": "1"})
    journal.close()
    assert [one for one in fsyncs if one[0]] == [fsyncs.of(tmp_path)]


def test_a_journal_whose_name_cannot_reach_the_disk_refuses_every_line(tmp_path, fsyncs):
    fsyncs.fail_directories = True
    journal = records.Journal(str(tmp_path / "out" / "kills.jsonl"))
    for jobid in ("1", "2"):
        with pytest.raises(OSError):
            journal.write({"jobid": jobid})
    journal.close()
    assert journal.lines == 0


def test_a_journal_whose_new_directories_cannot_reach_the_disk_takes_them_back(tmp_path,
                                                                               fsyncs):
    out = tmp_path / "out" / "actions"
    fsyncs.fail_directories = True
    journal = records.Journal(str(out / "kills.jsonl"))
    with pytest.raises(OSError):
        journal.write({"jobid": "1"})
    assert list(tmp_path.iterdir()) == [], "a directory whose name is not on disk was kept"
    fsyncs.fail_directories = False
    with pytest.raises(OSError, match="could not be started"):
        journal.write({"jobid": "2"})
    assert list(tmp_path.iterdir()) == [] and journal.lines == 0
    since = len(fsyncs)
    later = records.Journal(str(out / "kills.jsonl"))
    later.write({"jobid": "3"})
    later.close()
    assert {one for one in fsyncs[since:] if one[0]} == {
        fsyncs.of(tmp_path), fsyncs.of(tmp_path / "out"), fsyncs.of(out)}


def test_new_directories_reach_the_disk_once_and_existing_ones_are_left_alone(tmp_path,
                                                                              fsyncs):
    base = tmp_path / "a" / "b"
    records.make_directories(str(base), str(base / "actions"), str(base / "notices"))
    assert sorted(one for one in fsyncs if one[0]) == sorted(
        [fsyncs.of(tmp_path), fsyncs.of(tmp_path / "a"), fsyncs.of(base)])
    first = len(fsyncs)
    records.make_directories(str(base), str(base / "actions"))
    assert fsyncs[first:] == []


def test_directories_whose_names_cannot_reach_the_disk_are_taken_back(tmp_path, fsyncs):
    fsyncs.fail_directories = True
    base = tmp_path / "a" / "b"
    with pytest.raises(OSError):
        records.make_directories(str(base), str(base / "actions"))
    assert list(tmp_path.iterdir()) == []


def test_a_directory_that_cannot_be_made_takes_back_only_what_was_made(tmp_path):
    (tmp_path / "kept").mkdir()
    (tmp_path / "file").write_text("")
    with pytest.raises(OSError):
        records.make_directories(str(tmp_path / "kept" / "new"), str(tmp_path / "file"))
    assert sorted(path.name for path in tmp_path.iterdir()) == ["file", "kept"]
    assert list((tmp_path / "kept").iterdir()) == []


def test_a_mode_that_was_asked_for_is_applied_before_any_content(tmp_path):
    import os
    import stat

    path = str(tmp_path / "private")
    records.write_atomic(path, "secret", records.FILE_MODE)
    assert stat.S_IMODE(os.stat(path).st_mode) == records.FILE_MODE


def test_a_time_the_platform_cannot_show_is_written_as_unknown():
    assert records.utcnow(0) == "1970-01-01T00:00:00Z"
    for when in (1e20, -1, float("nan"), 10 ** 400):
        assert records.utcnow(when) == "?"


def test_a_toml_file_that_is_not_toml_is_refused_by_name(tmp_path):
    from sgpu.sweep.settings import ConfigError
    path = tmp_path / "recipients.toml"
    path.write_text("alice = \n")
    with pytest.raises(ConfigError) as raised:
        records.load_toml(str(path))
    assert str(raised.value).startswith("cannot parse %s: " % path)


def test_a_toml_file_that_cannot_be_opened_is_refused_by_name(tmp_path):
    from sgpu.sweep.settings import ConfigError
    with pytest.raises(ConfigError) as raised:
        records.load_toml(str(tmp_path))
    assert str(raised.value).startswith("cannot read %s: " % tmp_path)


def test_a_toml_file_that_is_absent_reads_as_empty(tmp_path):
    assert records.load_toml(str(tmp_path / "absent.toml")) == {}


def test_a_toml_file_that_cannot_be_looked_up_is_refused_by_name(tmp_path, stat_fails):
    from sgpu.sweep.settings import ConfigError
    path = tmp_path / "recipients.toml"
    path.write_text('alice = "a@example.edu"\n')
    stat_fails(path)
    with pytest.raises(ConfigError) as raised:
        records.load_toml(str(path))
    assert str(raised.value) == "cannot read %s: Input/output error" % path


def test_a_listing_names_the_matches_and_a_missing_directory_has_none(tmp_path):
    for name in ("kills_a.jsonl", "kills_b.jsonl.last", "email_a.jsonl"):
        (tmp_path / name).write_text("")
    assert records.listed(str(tmp_path), "kills_*.jsonl") == [str(tmp_path / "kills_a.jsonl")]
    assert records.listed(str(tmp_path / "none"), "*") == []
    assert records.present(str(tmp_path / "email_a.jsonl"))
    assert not records.present(str(tmp_path / "none" / "email_a.jsonl"))
