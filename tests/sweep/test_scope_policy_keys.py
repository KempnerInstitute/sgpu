import pytest

from sgpu.scope.errors import ScopeError
from sgpu.sweep import pipeline, preflight, settings, sweep

MISSPELLED = [
    ("[thresholds]\nedegs = [0.1, 10, 20, 40]\n", "[thresholds] does not take 'edegs'"),
    ("[thresholds.timeslice.wasteful]\ngpuu = 0.1\n",
     "[thresholds.timeslice.wasteful] names no percentage metric 'gpuu'"),
    ('[defaults]\nverdict_windw = "60m"\n', "[defaults] does not take 'verdict_windw'"),
    ("[prometheus]\nsampling_perod = 30\n", "[prometheus] does not take 'sampling_perod'"),
    ("[threshold]\nedges = [0.1, 10, 20, 40]\n", "sgpu scope reads no table [threshold];"),
]


def _round_files(tmp_path, monkeypatch, scope_body: str) -> None:
    scope = tmp_path / "scope.toml"
    scope.write_text(scope_body)
    path = tmp_path / "sweep.toml"
    path.write_text('[sweep]\npartitions = ["gpu"]\n[paths]\nbase = "%s"\n'
                    '[store]\nnolock = false\n' % (tmp_path / "out"))
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(path))
    monkeypatch.setenv("SGPU_SCOPE_CONFIG", str(scope))
    settings._CONFIG_CACHE.clear()


@pytest.mark.parametrize("body,expect", MISSPELLED)
def test_a_sweep_round_with_a_misspelled_policy_key_measures_nothing(tmp_path, monkeypatch,
                                                                     capsys, body, expect):
    _round_files(tmp_path, monkeypatch, body)
    measured = []
    monkeypatch.setattr(preflight, "probe", lambda cfg: measured.append("probe") or 0)
    monkeypatch.setattr(sweep, "sweep_one_partition",
                        lambda partition, plan: measured.append(partition) or 0)

    assert pipeline.main(["--sweep"]) == 1
    assert measured == []
    err = capsys.readouterr().err
    assert "its config : not loaded: %s" % expect in err
    assert "Refusing to run" in err


@pytest.mark.parametrize("body,expect", MISSPELLED)
def test_the_sweep_plan_refuses_a_misspelled_policy_key(tmp_path, monkeypatch, body, expect):
    _round_files(tmp_path, monkeypatch, body)
    with pytest.raises(ScopeError) as raised:
        sweep.plan_for(sweep.Settings(partitions=("gpu",), window="180m"), None)
    assert str(raised.value).startswith(expect), str(raised.value)


def test_a_sweep_round_measures_with_the_cutoff_the_file_names(tmp_path, monkeypatch):
    _round_files(tmp_path, monkeypatch, "[thresholds]\nedges = [0.1, 10, 20, 40]\n")
    plan = sweep.plan_for(sweep.Settings(partitions=("gpu",), window="180m"),
                          type("Args", (), {"dry_run": False})())
    assert plan.sweep_options.thresholds.edge("wasteful") == 0.1
