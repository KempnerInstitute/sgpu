import subprocess
import sys

from sgpu.sweep import cli, preflight


def _usage() -> str:
    import click
    import typer

    group = typer.main.get_command(cli.app)
    return group.get_help(click.Context(group, info_name="sgpu sweep", terminal_width=cli.WIDTH))


CREDENTIALED = "https://someuser:glc_NOT_A_REAL_TOKEN@prom.example.net/api/prom"


def test_a_credential_is_scrubbed_out_of_a_message_that_carries_it():
    text = "401 Client Error: Unauthorized for url: %s/query" % CREDENTIALED
    assert "glc_NOT_A_REAL_TOKEN" not in preflight.scrub(text, CREDENTIALED)
    assert "glc_NOT_A_REAL_TOKEN" not in preflight.scrub(text)
    assert preflight.scrub("connection refused") == "connection refused"


def test_the_report_prints_the_endpoint_redacted(monkeypatch, capsys):
    monkeypatch.setattr(preflight.config, "resolve_prometheus",
                        lambda cfg: (CREDENTIALED, 60))
    monkeypatch.setattr(preflight.config, "endpoint_source", lambda cfg: "a test")
    preflight.describe(preflight.resolve())
    printed = capsys.readouterr()
    assert "glc_NOT_A_REAL_TOKEN" not in printed.out + printed.err
    assert "***@prom.example.net" in printed.out


def test_an_unreachable_endpoint_does_not_publish_the_credential(monkeypatch, capsys):
    monkeypatch.setattr(preflight.config, "resolve_prometheus",
                        lambda cfg: (CREDENTIALED, 60))

    def explode(cfg, timeout):
        raise RuntimeError("Max retries exceeded with url: %s/query" % CREDENTIALED)

    monkeypatch.setattr(preflight, "client_from_config", explode)
    assert preflight.probe(preflight.resolve()) == 1
    printed = capsys.readouterr()
    assert "glc_NOT_A_REAL_TOKEN" not in printed.out + printed.err
    assert "unreachable" in printed.err


def test_the_action_stages_never_touch_jobscope(tmp_path, monkeypatch):
    from sgpu.sweep import pipeline, records, settings
    from sgpu.sweep import preflight as pf

    path = tmp_path / "config.toml"
    path.write_text('[sweep]\npartitions = ["gpu"]\n[paths]\nbase = "%s"\n'
                    '[store]\nnolock = false\n[mail]\ndomain = "example.edu"\n'
                    % (tmp_path / "out"))
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(path))
    settings._CONFIG_CACHE.clear()
    layout = settings.Layout(str(tmp_path / "out"))
    layout.ensure()

    now = records.utcnow()
    observation = dict(schema=1, run_id=now, partition="gpu", jobid="1", name="t",
                       user="alice", account="lab", label="wasteful", verdict="wasteful",
                       window="180m", withheld="", qualified=True, summary="idle",
                       sweep_metrics={}, verdict_metrics=[], observed_at=now)
    import json
    (tmp_path / "out" / "idle_gpu.jsonl.last").write_text(json.dumps(observation) + "\n")
    (tmp_path / "out" / "idle_gpu.health.json.last").write_text(json.dumps(
        dict(partition="gpu", run_id=now, swept_at=now, window="180m", healthy=True,
             identity_ok=True, slurm_jobs=1, classified_jobs=1, measured_jobs=1,
             no_data_jobs=0, wasteful_jobs=1, qualified_jobs=1, power_units=1,
             zero_power_units=0, coverage=0.99, reasons=[], notes=[])))

    def forbidden(*args, **kwargs):
        raise AssertionError("an action stage reached for the measurement layer")

    monkeypatch.setattr(pf, "check", forbidden)
    monkeypatch.setattr(pf, "resolve", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)

    assert pipeline.main(["--kill", "--email"]) == 0


def test_one_jobscope_config_is_resolved_per_round(tmp_path, monkeypatch):
    from sgpu.sweep import pipeline, settings, sweep
    from sgpu.sweep import preflight as pf

    path = tmp_path / "config.toml"
    path.write_text('[sweep]\npartitions = ["gpu"]\n[paths]\nbase = "%s"\n'
                    '[store]\nnolock = false\n' % (tmp_path / "out"))
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(path))
    settings._CONFIG_CACHE.clear()

    loads = []
    real_load = pf.config.load_config

    def counted(*args, **kwargs):
        loads.append(1)
        return real_load(*args, **kwargs)

    monkeypatch.setattr(pf.config, "load_config", counted)
    monkeypatch.setattr(pf, "probe", lambda cfg: 0)
    monkeypatch.setattr(sweep, "sweep_one_partition", lambda partition, plan: 0)
    monkeypatch.setattr(pipeline, "round_verdict", lambda round: None)

    assert pipeline.main(["--sweep"]) == 0
    assert len(loads) == 1, "sgpu scope's config was loaded %d times, not once" % len(loads)


def test_the_step_listing_cannot_be_broken_by_an_unimportable_step(monkeypatch):
    import sgpu.sweep
    from sgpu.sweep import cli

    monkeypatch.setitem(sys.modules, "sgpu.sweep.health_gate", None)
    monkeypatch.delattr(sgpu.sweep, "health_gate", raising=False)
    printed = _usage()
    for name in cli.BLURBS:
        assert name in printed


def test_a_step_that_cannot_be_imported_is_a_sentence_not_a_traceback(monkeypatch, capsys):

    import sgpu.sweep
    from sgpu.sweep import cli

    monkeypatch.setitem(sys.modules, "sgpu.sweep.health_gate", None)
    monkeypatch.delattr(sgpu.sweep, "health_gate", raising=False)
    assert cli.main(["health-gate", "snap.json"]) == 1
    err = capsys.readouterr().err
    assert "cannot run here" in err and "sgpu sweep preflight" in err
    assert "health-gate" in err


def test_an_unknown_step_is_refused_rather_than_imported(capsys):
    from sgpu.sweep import cli

    assert cli.main(["bogus"]) == 2
    assert "No such command" in capsys.readouterr().err


def test_a_jobscope_missing_its_own_dependencies_is_not_called_unreachable(monkeypatch,
                                                                         capsys):
    def no_requests(cfg, timeout):
        raise ImportError("No module named 'requests'")

    monkeypatch.setattr(preflight, "client_from_config", no_requests)
    assert preflight.probe(preflight.resolve()) == 1
    err = capsys.readouterr().err
    assert "cannot query" in err and "requests" in err
    assert "unreachable" not in err
    assert "missing from this environment" in err
