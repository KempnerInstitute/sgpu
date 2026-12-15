"""The store named by each caller of the round lock."""

import pytest

from sgpu.sweep import email_user, kill_jobs, load_actions, pipeline, settings


class Stop(Exception):
    pass


def _recording(monkeypatch):
    seen = {}

    def fake(directory, active=True, store=""):
        seen.update(directory=directory, active=active, store=store)
        raise Stop

    monkeypatch.setattr(settings, "round_lock", fake)
    return seen


def test_a_round_names_its_store_for_the_round_lock(tmp_path, monkeypatch):
    base = tmp_path / "base"
    store = tmp_path / "db" / "idle.sqlite3"
    monkeypatch.setenv("SGPU_SWEEP_BASE", str(base))
    monkeypatch.setenv("SGPU_SWEEP_DB", str(store))
    seen = _recording(monkeypatch)
    try:
        pipeline.main(["--sweep", "gpu"])
    except Stop:
        pass
    assert seen["store"] == str(store)
    assert seen["directory"] == str(base)


@pytest.mark.parametrize("explicit", [True, False])
def test_load_actions_names_its_store_for_the_round_lock(tmp_path, monkeypatch, explicit):
    store = str(tmp_path / "x.sqlite3") if explicit else ""
    seen = _recording(monkeypatch)
    with pytest.raises(Stop):
        load_actions.run_from(load_actions.LoadActionsArgs(db=store))
    assert seen["store"] == (store or settings.layout().db)


def test_kill_jobs_names_the_store_for_the_round_lock(monkeypatch):
    seen = _recording(monkeypatch)
    with pytest.raises(Stop):
        kill_jobs.run_from(kill_jobs.KillJobsArgs())
    assert seen == {"directory": settings.layout().base, "active": False,
                    "store": settings.layout().db}


def test_email_user_names_the_store_for_the_round_lock(tmp_path, monkeypatch):
    grouping = tmp_path / "grouping.json"
    grouping.write_text("{}")
    out = tmp_path / "out"
    notices = tmp_path / "notices"
    out.mkdir()
    notices.mkdir()
    store = str(tmp_path / "y.sqlite3")
    args = email_user.EmailUsersArgs(grouping=str(grouping), out=str(out),
                                    notices=str(notices), db=store)
    seen = _recording(monkeypatch)
    with pytest.raises(Stop):
        email_user.run_from(args)
    assert seen["store"] == store
    assert seen["active"] is False
