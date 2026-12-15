import os
import sqlite3

import pytest

from sgpu import _cliutil
from sgpu.scope import store
from sgpu.sweep import health_gate, kill_jobs, load_store, query, settings

NAMES = ("review#1.sqlite3", "a?b.sqlite3", "c%41d.sqlite3", "e f.sqlite3",
         "d#?%41 e/inner.sqlite3")

READERS = (
    pytest.param(lambda path: store.connect(path, read_only=True), {}, id="scope"),
    pytest.param(lambda path: store.connect(path, nolock=True, read_only=True), {},
                 id="scope-nolock"),
    pytest.param(query.connect, {}, id="sweep-query"),
    pytest.param(query.connect, {settings.NOLOCK_ENV: "1"}, id="sweep-query-nolock"),
)

WRITERS = (
    pytest.param(lambda path: store.connect(path, nolock=True), id="scope-nolock"),
    pytest.param(lambda path: load_store.connect(path, nolock=True), id="sweep-nolock"),
)


def _stored(tmp_path, name):
    """A database at ``name`` under ``tmp_path`` whose one row is ``name``."""
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(path))
    db.execute("CREATE TABLE marker (name TEXT)")
    db.execute("INSERT INTO marker VALUES (?)", (name,))
    db.commit()
    db.close()
    return str(path)


def _files(tmp_path):
    return sorted(str(found.relative_to(tmp_path)) for found in tmp_path.rglob("*"))


def _file_of(db):
    return os.path.realpath(db.execute("PRAGMA database_list").fetchone()[2])


@pytest.fixture
def opened(monkeypatch):
    """The file each later sqlite3.connect call opened, and whether that connection could write."""
    seen = []
    real = sqlite3.connect

    def connect(*args, **kwargs):
        db = real(*args, **kwargs)
        try:
            db.execute("CREATE TABLE written (x)")
            db.execute("DROP TABLE written")
            seen.append((_file_of(db), True))
        except sqlite3.OperationalError:
            seen.append((_file_of(db), False))
        return db

    monkeypatch.setattr(sqlite3, "connect", connect)
    return seen


@pytest.mark.parametrize("path,read_only,nolock,uri", [
    ("/tmp/review#1.sqlite3", True, False, "file:///tmp/review%231.sqlite3?mode=ro"),
    ("/tmp/a?b %41.sqlite3", True, True, "file:///tmp/a%3Fb%20%2541.sqlite3?mode=ro&nolock=1"),
    ("/tmp/plain.sqlite3", False, True, "file:///tmp/plain.sqlite3?nolock=1"),
    ("/tmp/plain.sqlite3", False, False, "file:///tmp/plain.sqlite3"),
])
def test_a_sqlite_uri_encodes_the_whole_path(path, read_only, nolock, uri):
    assert _cliutil.sqlite_uri(path, read_only, nolock) == uri


def test_a_sqlite_uri_names_a_relative_path_by_its_absolute_path():
    assert _cliutil.sqlite_uri("a#b") == "file://%s/a%%23b" % os.getcwd()


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("opener,env", READERS)
def test_a_reader_opens_the_named_store_read_only_and_creates_nothing(tmp_path, monkeypatch, name,
                                                                     opener, env):
    for variable, value in env.items():
        monkeypatch.setenv(variable, value)
    path = _stored(tmp_path, name)
    before = _files(tmp_path)
    db = opener(path)
    try:
        assert _file_of(db) == os.path.realpath(path)
        assert db.execute("SELECT name FROM marker").fetchall() == [(name,)]
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            db.execute("CREATE TABLE written (x)")
    finally:
        db.close()
    assert _files(tmp_path) == before


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("opener,env", READERS)
def test_a_reader_of_a_missing_store_creates_no_file(tmp_path, monkeypatch, name, opener, env):
    for variable, value in env.items():
        monkeypatch.setenv(variable, value)
    (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
    before = _files(tmp_path)
    with pytest.raises((sqlite3.OperationalError, SystemExit)):
        opener(str(tmp_path / name)).close()
    assert _files(tmp_path) == before


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("opener", WRITERS)
def test_a_writer_without_locks_makes_the_named_store_and_no_other_file(tmp_path, name, opener):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    before = _files(tmp_path)
    db = opener(str(path))
    try:
        assert _file_of(db) == os.path.realpath(path)
    finally:
        db.close()
    assert _files(tmp_path) == sorted(before + [name])


@pytest.mark.parametrize("nolock", ["0", "1"])
@pytest.mark.parametrize("name", NAMES)
def test_the_health_gate_reads_the_named_store_read_only(tmp_path, monkeypatch, opened, name,
                                                         nolock):
    monkeypatch.setenv(settings.NOLOCK_ENV, nolock)
    path = _stored(tmp_path, name)
    opened.clear()
    before = _files(tmp_path)
    assert health_gate.run_from(health_gate.HealthGateArgs(db=path)) == 0
    assert opened == [(os.path.realpath(path), False)]
    assert _files(tmp_path) == before


@pytest.mark.parametrize("nolock", ["0", "1"])
@pytest.mark.parametrize("name", NAMES)
def test_the_kill_stage_reads_the_named_store_read_only(tmp_path, monkeypatch, opened, name,
                                                        nolock):
    monkeypatch.setenv(settings.NOLOCK_ENV, nolock)
    path = _stored(tmp_path, name)
    (tmp_path / "out").mkdir()
    opened.clear()
    before = _files(tmp_path)
    kill_jobs.unresolved(path, str(tmp_path / "out"))
    assert opened == [(os.path.realpath(path), False)]
    assert _files(tmp_path) == before
