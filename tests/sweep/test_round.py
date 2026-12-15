import dataclasses
import json
import os
import pathlib
import subprocess
import sys
import textwrap
import time

import pytest

from sgpu.scope import config as jconfig
from sgpu.scope import job_eff
from sgpu.scope.config import Thresholds
from sgpu.sweep import cli, disruption, health_gate, kill_jobs, sweep
from sgpu.sweep.scheduler import JobNow
from sgpu.sweep.vocabulary import QUALIFIER
from tests import child_env
from tests.destinations import locked_directory

from .conftest import measurement

STEP = 60

START = 1_790_000_000


class _Args:
    dry_run = False
    no_write = False


@dataclasses.dataclass
class _Held:
    gpus: int = 2
    nodelist: str = "n1"
    nodes: str = "1"
    gpu_model: str = "h100"
    start: int = START
    timelimit: str = "1-00:00:00"
    timelimit_s: int = 86400
    cpus: int = 16
    mem_bytes: int = 64 * 1024 ** 3
    gpu_types: tuple = ()
    gpu_sharing: tuple = ()
    gpus_by_node: dict | None = None


def _cfg(timeslice=None):
    return jconfig.Config(
        prometheus_url=None, sampling_period=STEP, sampling_period_explicit=False,
        site_prom_config_path=None, thresholds=Thresholds(),
        defaults=jconfig.Defaults(workers=2, timeout=30.0),
        timeslice_thresholds=timeslice or Thresholds())


def _plan(tmp_path, args=None, window="180m", timeslice=None):
    chosen = sweep.Settings(partitions=("gpu",), window=window, min_elapsed="30m",
                            out_dir=str(tmp_path / "out"))
    return sweep.plan_for(chosen, args or _Args(), _cfg(timeslice))


def _idle_cpu(node, index):
    return "1.0"


def _series(jobs, samples=200, end=None, cpu=_idle_cpu):
    """Typed rows for each (jobid, gpu, busy_tail[, node[, uuid]]) ending a step before ``end``.

    ``cpu(node, index)`` gives the CPU% reading as text, empty for a missing sample; with
    ``cpu=None`` there is no CPU% column at all.
    """
    end = int(time.time()) - 30 if end is None else end
    rows = []
    for jobid, gpu, busy_tail, *placed in jobs:
        node = placed[0] if placed else "n1"
        uuid = placed[1] if len(placed) > 1 else "GPU-%s-%s" % (node, gpu)
        for index in range(samples):
            busy = index >= samples - busy_tail
            row = {"JOBID": jobid, "USER": "alice", "EPOCH": end - (samples - 1 - index) * STEP,
                   "TIME": "t", "NODE": node, "GPU": gpu, "MODEL": "NVIDIA H100", "UUID": uuid,
                   "GPU%": 88.0 if busy else 0.0, "POWER_W": 300.0 if busy else 60.0}
            if cpu:
                reading = cpu(node, index)
                row["CPU%"] = float(reading) if reading else None
            rows.append(row)
    return rows


@pytest.fixture
def cluster(monkeypatch):
    state = {"series": [], "held": {}, "identity": {}, "live": {}, "gpus": {}}

    def measure(request, cfg, timeout, workers, specs, step, **fetch):
        rows = state["series"]
        wanted = getattr(request, "jobids", None)
        if wanted:
            rows = [row for row in rows if row["JOBID"] in wanted]
        return measurement(rows, {jobid: job_eff.JobRuntime(6 * 3600, True)
                                  for jobid in state["held"]})

    monkeypatch.setattr(sweep, "measure_timeseries", measure)
    monkeypatch.setattr(sweep, "identity_for",
                        lambda partition, min_elapsed, timeout: dict(state["identity"]))
    monkeypatch.setattr(sweep.slurm, "fetch",
                        lambda jobids, timeout: {j: state["held"][j] for j in jobids
                                                 if j in state["held"]})
    monkeypatch.setattr(sweep.allocation, "live_jobs",
                        lambda jobids, timeout: state["live"])
    monkeypatch.setattr(sweep.allocation, "configured_gpus",
                        lambda hosts, timeout: dict(state["gpus"]))
    monkeypatch.setattr(sweep.disruption, "snapshot", lambda *a, **k: {"disruption_ok": True})
    monkeypatch.setattr(sweep.storage_health, "snapshot", lambda *a, **k: {})
    monkeypatch.setattr(sweep.status_page, "snapshot", lambda *a, **k: {})
    monkeypatch.setattr(sweep.health_gate, "bounds_for",
                        lambda partition: sweep.health_gate.HealthBounds())
    return state


def _identity(*jobids):
    return {j: {"jobid": j, "name": "train", "user": "alice", "account": "lab",
                "gres": "gpu:2", "node": "n1"} for j in jobids}


def _records(tmp_path):
    path = tmp_path / "out" / "idle_gpu.jsonl"
    return {r["jobid"]: r for r in map(json.loads, path.read_text().splitlines())}


def test_a_job_idle_on_every_gpu_past_the_window_is_confirmed(tmp_path, cluster):
    cluster["series"] = _series([("7", "0", 0), ("7", "1", 0)])
    cluster["held"] = {"7": _Held()}
    cluster["identity"] = _identity("7")
    assert sweep.sweep_one_partition("gpu", _plan(tmp_path)) == 0
    record = _records(tmp_path)["7"]
    assert record["qualified"] is True
    assert record["idle_now_s"] == 199 * STEP and record["min_idle_s"] == 10800
    assert record["start_s"] == START and record["gpus_alloc"] == 2
    health = json.loads((tmp_path / "out" / "idle_gpu.health.json").read_text())
    assert health["qualified_jobs"] == 1 and health["classified_jobs"] == 1
    assert health["either_qualified_jobs"] == 1


def test_one_busy_gpu_keeps_the_job_from_being_confirmed(tmp_path, cluster):
    cluster["series"] = _series([("8", "0", 0), ("8", "1", 5)])
    cluster["held"] = {"8": _Held()}
    cluster["identity"] = _identity("8")
    sweep.sweep_one_partition("gpu", _plan(tmp_path))
    record = _records(tmp_path)["8"]
    assert record["label"] == "wasteful", "the window mean alone still reads idle"
    assert record["idle_now_s"] == 0 and record["qualified"] is False


def test_a_job_whose_series_misses_an_allocated_gpu_is_not_confirmed(tmp_path, cluster):
    cluster["series"] = _series([("9", "0", 0)])
    cluster["held"] = {"9": _Held(gpus=2)}
    cluster["identity"] = _identity("9")
    sweep.sweep_one_partition("gpu", _plan(tmp_path))
    record = _records(tmp_path)["9"]
    assert record["qualified"] is False
    assert "covers 1 GPU(s) and the job holds 2" in record["idle_evidence"]


def test_a_series_that_stopped_is_not_evidence_of_idleness(tmp_path, cluster):
    cluster["series"] = _series([("10", "0", 0)], end=int(time.time()) - 3600)
    cluster["held"] = {"10": _Held(gpus=1)}
    cluster["identity"] = _identity("10")
    sweep.sweep_one_partition("gpu", _plan(tmp_path))
    record = _records(tmp_path)["10"]
    assert record["qualified"] is False and "stale" in record["idle_evidence"]


@pytest.mark.parametrize("samples,qualifies", [(181, False), (182, False), (183, True)])
def test_exactly_the_window_of_idleness_is_not_enough(tmp_path, cluster, samples, qualifies):
    cluster["series"] = _series([("11", "0", 0)], samples=samples)
    cluster["held"] = {"11": _Held(gpus=1)}
    cluster["identity"] = _identity("11")
    sweep.sweep_one_partition("gpu", _plan(tmp_path))
    record = _records(tmp_path)["11"]
    assert record["idle_now_s"] == (samples - 1) * STEP
    assert record["qualified"] is qualifies


def test_a_preview_writes_nothing(tmp_path, cluster, capsys):
    class Preview(_Args):
        no_write = True

    cluster["series"] = _series([("7", "0", 0), ("7", "1", 0)])
    cluster["held"] = {"7": _Held()}
    cluster["identity"] = _identity("7")
    assert sweep.sweep_one_partition("gpu", _plan(tmp_path, Preview())) == 0
    assert not (tmp_path / "out").exists()
    out = capsys.readouterr().out
    assert "Nothing written" in out
    assert {"jobid", "verdict", "confirmed", "7"} <= set(out.split())


def test_a_dry_run_only_names_what_it_would_verify(tmp_path, cluster, capsys):
    class Dry(_Args):
        dry_run = True

    cluster["series"] = _series([("7", "0", 0), ("7", "1", 0)])
    cluster["held"] = {"7": _Held()}
    assert sweep.sweep_one_partition("gpu", _plan(tmp_path, Dry())) == 0
    assert "would verify 7" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_an_empty_partition_records_health_and_nothing_else(tmp_path, cluster, capsys):
    cluster["series"] = []
    assert sweep.sweep_one_partition("gpu", _plan(tmp_path)) == 0
    assert (tmp_path / "out" / "idle_gpu.health.json").exists()
    assert not (tmp_path / "out" / "idle_gpu.jsonl").exists()
    assert "nothing to record" in capsys.readouterr().err


def test_unloaded_observations_that_cannot_be_kept_fail_the_partition_and_survive(
        tmp_path, cluster, capsys, replace_fails):
    out = tmp_path / "out"
    out.mkdir()
    unloaded = out / "idle_gpu.jsonl"
    unloaded.write_text('{"run_id": "earlier"}\n')
    health = out / "idle_gpu.health.json"
    health.write_text('{"run_id": "earlier"}\n')
    plan = _plan(tmp_path)
    replace_fails(unloaded)
    cluster["series"] = _series([("7", "0", 0), ("7", "1", 0)])
    cluster["held"] = {"7": _Held()}
    cluster["identity"] = _identity("7")

    assert sweep.sweep_one_partition("gpu", plan) == 1

    assert unloaded.read_text() == '{"run_id": "earlier"}\n'
    assert health.read_text() == '{"run_id": "earlier"}\n'
    assert sorted(p.name for p in out.iterdir()) == [health.name, unloaded.name]
    err = capsys.readouterr().err
    assert "idle_gpu.jsonl was never loaded and could not be kept" in err
    assert "sgpu sweep load-jobs %s" % unloaded in err


def test_a_failed_partition_query_is_a_failure_with_only_an_unhealthy_snapshot(
        tmp_path, cluster, monkeypatch):
    def broken(*args, **kwargs):
        raise sweep.ScopeError("prometheus answered 503")

    monkeypatch.setattr(sweep, "measure_timeseries", broken)
    assert sweep.sweep_one_partition("gpu", _plan(tmp_path)) == 1
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["idle_gpu.health.json"]
    health = json.loads((tmp_path / "out" / "idle_gpu.health.json").read_text())
    assert (health["healthy"], health["reasons"]) == (
        False, ["the sweep measured none of this partition's jobs: prometheus answered 503"])


def test_an_identity_lookup_failure_is_recorded_for_the_gate(tmp_path, cluster, monkeypatch):
    def broken(partition, min_elapsed, timeout):
        raise sweep.ScopeError("squeue timed out")

    monkeypatch.setattr(sweep, "identity_for", broken)
    cluster["series"] = _series([("7", "0", 0), ("7", "1", 0)])
    cluster["held"] = {"7": _Held()}
    sweep.sweep_one_partition("gpu", _plan(tmp_path))
    health = json.loads((tmp_path / "out" / "idle_gpu.health.json").read_text())
    assert health["identity_ok"] is False and "silent_nodes" not in health


def test_an_allocation_lookup_failure_leaves_the_job_unconfirmed(tmp_path, cluster,
                                                                 monkeypatch):
    def broken(jobids, timeout):
        raise sweep.ScopeError("sacct timed out")

    monkeypatch.setattr(sweep.slurm, "fetch", broken)
    cluster["series"] = _series([("7", "0", 0), ("7", "1", 0)])
    cluster["held"] = {"7": _Held()}
    cluster["identity"] = _identity("7")
    sweep.sweep_one_partition("gpu", _plan(tmp_path))
    record = _records(tmp_path)["7"]
    assert record["qualified"] is False and "no allocation" in record["idle_evidence"]


def test_run_sweeps_every_partition_and_reports_the_worst_status(tmp_path, cluster,
                                                                 monkeypatch, capsys):
    seen = []
    plan = _plan(tmp_path)
    monkeypatch.setattr(sweep, "plan_for", lambda chosen, args: plan)
    monkeypatch.setattr(sweep, "sweep_one_partition",
                        lambda partition, plan: seen.append(partition) or
                        (1 if partition == "b" else 0))
    chosen = sweep.Settings(partitions=("a", "b", "c"))
    assert sweep.run(chosen, _Args()) == 1
    assert seen == ["a", "b", "c"]
    assert "3 partition(s)" in capsys.readouterr().err


def test_a_sweep_with_no_partitions_anywhere_is_a_usage_error(tmp_path, capsys):
    config = tmp_path / "sweep.toml"
    config.write_text("[sweep]\nwindow = \"60m\"\n")
    assert sweep.run_from(sweep.SweepStepArgs(config=str(config))) == 2
    assert "no partitions to sweep" in capsys.readouterr().err


@pytest.mark.parametrize("case", ["a file", "a locked directory"])
def test_a_sweep_refuses_an_output_directory_it_cannot_write_before_it_measures(
        tmp_path, monkeypatch, capsys, case):
    measured = []
    monkeypatch.setattr(sweep, "run", lambda chosen, args: measured.append(chosen) or 0)
    if case == "a file":
        out = tmp_path / "out"
        out.write_text("")
        why = "the directory of the round lock, could not be made and forced to disk"
    else:
        out = locked_directory(tmp_path)
        why = ("the round lock, could not be written (Permission denied). Nothing was "
               "done.")
    assert cli.invoke(["sweep", "--partition", "gpu", "--out", str(out)]) == 2
    assert why in capsys.readouterr().err
    assert measured == []


def test_a_sweep_makes_a_missing_output_directory_before_it_measures(tmp_path, monkeypatch):
    out = tmp_path / "absent" / "deeper"
    seen = []
    monkeypatch.setattr(sweep, "run", lambda chosen, args: seen.append(out.is_dir()) or 0)
    assert cli.invoke(["sweep", "--partition", "gpu", "--out", str(out)]) == 0
    assert seen == [True]


def test_an_unknown_sweep_key_is_refused(tmp_path):
    config = tmp_path / "sweep.toml"
    config.write_text("[sweep]\npartitons = [\"gpu\"]\n")
    with pytest.raises(sweep.ScopeError, match="does not know partitons"):
        sweep.settings_from(str(config))


def test_a_partition_string_is_refused_rather_than_read_letter_by_letter(tmp_path):
    config = tmp_path / "sweep.toml"
    config.write_text("[sweep]\npartitions = \"gpu\"\n")
    with pytest.raises(sweep.settings.ConfigError, match=r"^\[sweep\] partitions must be a list"):
        sweep.settings_from(str(config))


def _sweep_file(tmp_path, *lines):
    config = tmp_path / "sweep.toml"
    config.write_text("[sweep]\npartitions = [\"gpu\"]\n%s\n" % "\n".join(lines))
    return str(config)


ABOVE_0 = 'a duration above 0 such as "6h"'

A_DURATION = 'a duration such as "60m"'


@pytest.mark.parametrize("line,said", [
    ("min_idle = {}", "min_idle must be a string, not a table"),
    ("min_idle = 1800", "min_idle must be %s, not 1800" % A_DURATION),
    ("min_idle = \"\"", "min_idle must be %s, not ''" % A_DURATION),
    ("min_idle = \"3 hours\"", "min_idle must be %s, not '3 hours'" % A_DURATION),
    ("window = {}", "window must be a string, not a table"),
    ("window = 1800", "window must be %s, not 1800" % ABOVE_0),
    ("window = \"\"", "window must be %s, not ''" % ABOVE_0),
    ("window = \"3 hours\"", "window must be %s, not '3 hours'" % ABOVE_0),
    ("window = \"0s\"", "window must be %s, not '0s'" % ABOVE_0),
    ("min_elapsed = 0", "min_elapsed must be %s, not 0" % A_DURATION),
    ("workers = 0", "workers must be a whole number, 1 or more, not 0"),
    ("workers = \"4\"", "workers must be a whole number, 1 or more, not '4'"),
    ("out_dir = \"\"", "out_dir must name a directory, not ''"),
])
def test_a_malformed_sweep_value_is_refused_naming_its_key(tmp_path, line, said):
    with pytest.raises(sweep.settings.ConfigError) as raised:
        sweep.settings_from(_sweep_file(tmp_path, line))
    assert str(raised.value) == "[sweep] " + said


def test_only_a_sweep_key_left_out_takes_its_default(tmp_path):
    left_out = sweep.plan_for(sweep.settings_from(_sweep_file(tmp_path)), _Args(), _cfg())
    assert (left_out.window_label, left_out.min_idle) == ("180m", "180m")
    given = sweep.plan_for(sweep.settings_from(_sweep_file(tmp_path, "window = \"60m\"",
                                                           "min_idle = \"0s\"")),
                           _Args(), _cfg())
    assert (given.window_label, given.min_idle) == ("60m", "0s")


def _went_on(*args, **kwargs):
    raise AssertionError("it went on past a malformed [sweep] value or flag")


def test_the_sweep_step_refuses_a_malformed_sweep_value_before_it_plans(tmp_path, monkeypatch,
                                                                       capsys):
    monkeypatch.setattr(sweep, "plan_for", _went_on)
    assert sweep.main(["--config", _sweep_file(tmp_path, "min_idle = {}")]) == 2
    assert "[sweep] min_idle must be a string, not a table" in capsys.readouterr().err


def test_a_round_refuses_a_malformed_sweep_value_before_it_makes_or_locks_anything(
        tmp_path, monkeypatch, capsys):
    from sgpu.sweep import pipeline, preflight

    base = tmp_path / "out"
    monkeypatch.setattr(preflight, "check", _went_on)
    path = _sweep_file(tmp_path, "min_idle = 0")
    assert pipeline.main(["--config", path, "--base", str(base), "--sweep"]) == 2
    assert "[sweep] min_idle must be %s, not 0" % A_DURATION in capsys.readouterr().err
    assert not base.exists()


@pytest.mark.parametrize("flags,said", [
    (["--window", "0s"], "--window must be %s, not '0s'" % ABOVE_0),
    (["--window", ""], "--window must be %s, not ''" % ABOVE_0),
    (["--window", "3 hours"], "--window must be %s, not '3 hours'" % ABOVE_0),
    (["--workers", "0"], "--workers must be a whole number, 1 or more, not 0"),
    (["--partition", ""], "an empty name in --partition matches nothing; remove it"),
    (["--out", ""], "--out must name a directory, not ''"),
])
def test_the_sweep_step_refuses_a_malformed_flag_before_it_plans(tmp_path, monkeypatch, capsys,
                                                                flags, said):
    monkeypatch.setattr(sweep, "plan_for", _went_on)
    assert sweep.main(["--config", _sweep_file(tmp_path)] + flags) == 2
    assert "sweep: %s\n" % said in capsys.readouterr().err


@pytest.mark.parametrize("flags,said", [
    (["--window", "0s"], "--window must be %s, not '0s'" % ABOVE_0),
    (["--window", ""], "--window must be %s, not ''" % ABOVE_0),
    (["--workers", "0"], "--workers must be a whole number, 1 or more, not 0"),
])
def test_a_round_refuses_a_malformed_flag_before_it_makes_or_locks_anything(
        tmp_path, monkeypatch, capsys, flags, said):
    from sgpu.sweep import pipeline, preflight

    base = tmp_path / "out"
    monkeypatch.setattr(preflight, "check", _went_on)
    path = _sweep_file(tmp_path)
    assert pipeline.main(["--config", path, "--base", str(base), "--sweep"] + flags) == 2
    assert "sweep: %s\n" % said in capsys.readouterr().err
    assert not base.exists()


def _idle_job(cluster):
    cluster["series"] = _series([("7", "0", 0), ("7", "1", 0)])
    cluster["held"] = {"7": _Held()}
    cluster["identity"] = _identity("7")


def test_the_sweep_step_refuses_while_another_sweep_or_round_holds_its_output(
        tmp_path, cluster, monkeypatch, capsys):
    out = tmp_path / "out"
    monkeypatch.setattr(sweep.preflight, "resolve", _cfg)
    _idle_job(cluster)

    with sweep.settings.round_lock(str(out)):
        assert sweep.main(["--config", _sweep_file(tmp_path), "--out", str(out)]) == 2

    assert "sweep: another round holds %s" % (out / sweep.settings.LOCK_NAME) \
        in capsys.readouterr().err
    assert not list(out.iterdir()), "nothing written while the lock was held"


def test_the_sweep_step_writes_under_its_lock_and_releases_it(tmp_path, cluster, monkeypatch):
    out = tmp_path / "out"
    monkeypatch.setattr(sweep.preflight, "resolve", _cfg)
    _idle_job(cluster)
    held = []
    write = sweep.write_artifacts

    def watched(*args, **kwargs):
        held.append((out / sweep.settings.LOCK_NAME).exists())
        return write(*args, **kwargs)

    monkeypatch.setattr(sweep, "write_artifacts", watched)
    assert sweep.main(["--config", _sweep_file(tmp_path), "--out", str(out)]) == 0
    assert held == [True]
    assert (out / "idle_gpu.jsonl").exists() and (out / "idle_gpu.health.json").exists()
    assert not (out / sweep.settings.LOCK_NAME).exists()


def test_a_round_sweeps_under_its_own_lock_without_taking_it_twice(tmp_path, cluster,
                                                                   monkeypatch, capsys):
    from sgpu.sweep import pipeline, preflight

    base = tmp_path / "out"
    monkeypatch.setattr(preflight, "check", lambda cfg=None: (0, _cfg()))
    monkeypatch.setattr(health_gate, "bounds_for",
                        lambda partition, table=None: health_gate.HealthBounds())
    _idle_job(cluster)
    path = _sweep_file(tmp_path, "[store]", "nolock = false")

    assert pipeline.main(["--config", path, "--base", str(base), "--sweep"]) == 0

    assert (base / "idle_gpu.jsonl.last").exists(), "the round swept, wrote and loaded"
    assert (base / "idle_gpu.health.json.last").exists()
    assert not (base / sweep.settings.LOCK_NAME).exists()
    assert "another round holds" not in capsys.readouterr().err


def test_a_flag_given_well_formed_replaces_its_key(tmp_path):
    chosen = sweep.load_settings(_sweep_file(tmp_path, "window = \"60m\""), sweep.SweepStepArgs(
        partition=(" other ",), window="90m", workers=3, out=str(tmp_path / "o")))
    assert (chosen.partitions, chosen.window, chosen.workers, chosen.out_dir) == \
        (("other",), "90m", 3, str(tmp_path / "o"))


def test_flags_replace_the_configured_values(tmp_path):
    config = tmp_path / "sweep.toml"
    config.write_text("[sweep]\npartitions = [\"gpu\"]\nwindow = \"60m\"\nworkers = 2\n")
    chosen = sweep.load_settings(str(config), sweep.SweepStepArgs(
        partition=("other",), window="90m", workers=6, out=str(tmp_path / "o")))
    assert (chosen.partitions, chosen.window, chosen.workers, chosen.out_dir) == \
        (("other",), "90m", 6, str(tmp_path / "o"))


def _verified(tmp_path, cluster, series, held=None, timeslice=None):
    cluster["series"] = series
    cluster["held"] = {"7": held or _Held()}
    cluster["identity"] = _identity("7")
    sweep.sweep_one_partition("gpu", _plan(tmp_path, timeslice=timeslice))
    return _records(tmp_path)["7"]


def _observed(**over):
    record = {"jobid": "7", "start_s": START, "min_idle_s": 10800}
    record.update(over)
    return record


@pytest.mark.parametrize("cpu", [None, lambda node, index: ""], ids=["no-column", "no-samples"])
def test_a_job_whose_cpu_was_never_measured_is_only_gpu_wasteful(tmp_path, cluster, cpu):
    record = _verified(tmp_path, cluster, _series([("7", "0", 0), ("7", "1", 0)], cpu=cpu))
    assert record["verdict"] == "wasteful" and record["idle_now_s"] == 199 * STEP
    assert record["qualified"] is False and record["gpu_qualified"] is True
    assert "CPU% not measured on every node of the job" in record["summary"]


@pytest.mark.parametrize("cpu,qualifies", [
    (_idle_cpu, True),
    (lambda node, index: "1.0" if index < 190 else "", False),
    (lambda node, index: "1.0" if index < 5 else "", False),
], ids=["fresh", "stopped-ten-scrapes-ago", "reported-only-at-the-start"])
def test_cpu_that_stopped_reporting_is_not_measured(tmp_path, cluster, cpu, qualifies):
    record = _verified(tmp_path, cluster, _series([("7", "0", 0), ("7", "1", 0)], cpu=cpu))
    assert record["qualified"] is qualifies and record["gpu_qualified"] is True


@pytest.mark.parametrize("measured,qualifies", [(("n1", "n2"), True), (("n1",), False)])
def test_cpu_must_be_measured_on_every_node_of_the_job(tmp_path, cluster, measured, qualifies):
    cluster["live"] = _placed("gpu:h100:1(IDX:0)", "gpu:h100:1(IDX:0)")
    series = _series([("7", "0", 0, "n1"), ("7", "0", 0, "n2")],
                     cpu=lambda node, index: "1.0" if node in measured else "")
    record = _verified(tmp_path, cluster, series, _Held(gpus=2, nodelist="n1,n2", nodes="2"))
    assert record["qualified"] is qualifies and record["gpu_qualified"] is True


@pytest.mark.parametrize("cpu,verdict", [("1.9", "wasteful"), ("2.0", "inefficient")])
def test_a_measured_busy_cpu_keeps_a_job_off_wasteful(tmp_path, cluster, cpu, verdict):
    record = _verified(tmp_path, cluster, _series([("7", "0", 0), ("7", "1", 0)],
                                                  cpu=lambda node, index: cpu))
    assert record["verdict"] == verdict and record["qualified"] is (verdict == "wasteful")
    assert record["gpu_qualified"] is True


def test_a_policy_that_does_not_vote_on_cpu_does_not_need_it(tmp_path, cluster):
    record = _verified(tmp_path, cluster, _series([("7", "0", 0), ("7", "1", 0)], cpu=None),
                       timeslice=Thresholds(vote=("GPU%",)))
    assert record["qualified"] is True


def test_the_re_measurement_refuses_wasteful_without_cpu_but_not_gpu_wasteful(tmp_path, cluster):
    cluster["series"] = _series([("7", "0", 0), ("7", "1", 0)], cpu=lambda node, index: "")
    cluster["held"] = {"7": _Held()}
    cluster["live"] = _placed("gpu:h100:2(IDX:0-1)", nodelist="n1")
    cluster["gpus"] = {"n1": 2}
    plan = _plan(tmp_path)
    assert "CPU% not measured on every node" in sweep.recheck(_observed(), ["wasteful"], plan)
    assert isinstance(sweep.recheck(_observed(), ["gpu-wasteful"], plan), sweep.Evidence)


def test_a_re_measured_job_with_cpu_on_every_node_may_be_canceled(tmp_path, cluster):
    cluster["series"] = _series([("7", "0", 0), ("7", "1", 0)])
    cluster["held"] = {"7": _Held()}
    cluster["live"] = _placed("gpu:h100:2(IDX:0-1)", nodelist="n1")
    cluster["gpus"] = {"n1": 2}
    assert isinstance(sweep.recheck(_observed(), ["wasteful"], _plan(tmp_path)), sweep.Evidence)


def test_a_re_measured_job_on_gpus_slurm_indexes_otherwise_is_not_canceled(tmp_path, cluster):
    cluster["series"] = _series([("7", "0", 0), ("7", "1", 0)])
    cluster["held"] = {"7": _Held()}
    cluster["live"] = _placed("gpu:h100:2(IDX:1-2)", nodelist="n1")
    reason = sweep.recheck(_observed(), ["wasteful"], _plan(tmp_path))
    assert "GPU indices are 1,2 and the series come from minor numbers 0,1" in reason


def _placed(*details, nodelist="n1,n2"):
    return {"7": JobNow(jobid="7", states=("RUNNING",), user="alice", account="lab",
                        partition="gpu", start=START, nodes=len(details), nodelist=nodelist,
                        gpus=4, gres_detail=details)}


def test_two_series_on_one_node_do_not_qualify_a_job_on_two(tmp_path, cluster):
    cluster["live"] = _placed("gpu:h100:1(IDX:0)", "gpu:h100:1(IDX:0)")
    series = _series([("7", "0", 0, "n1"), ("7", "1", 0, "n1")])
    record = _verified(tmp_path, cluster, series, _Held(gpus=2, nodelist="n1,n2", nodes="2"))
    assert record["qualified"] is False and record["gpu_qualified"] is False
    assert "covers 2 GPU(s) on n1" in record["idle_evidence"]


@pytest.mark.parametrize("live,qualifies", [
    ({}, False),
    (_placed("gpu:h100:3(IDX:0-2)", "gpu:h100:1(IDX:0)"), True),
    (_placed("gpu:h100:2(IDX:0-1)", "gpu:h100:2(IDX:0-1)"), False),
], ids=["squeue-silent", "squeue-three-and-one", "squeue-two-and-two"])
def test_an_uneven_job_qualifies_only_on_slurms_per_node_counts(tmp_path, cluster, live,
                                                                 qualifies):
    cluster["live"] = live
    series = _series([("7", "0", 0, "n1"), ("7", "1", 0, "n1"), ("7", "2", 0, "n1"),
                      ("7", "0", 0, "n2")])
    record = _verified(tmp_path, cluster, series, _Held(gpus=4, nodelist="n1,n2", nodes="2"))
    assert record["qualified"] is qualifies, record["idle_evidence"]


@pytest.mark.parametrize("live,qualifies,said", [
    ({}, False, "no GPU count per node for the job's 2 nodes"),
    (_placed("gpu:h100:2(IDX:0-1)", "gpu:h100:2(IDX:0-1)"), True, ""),
], ids=["squeue-silent", "squeue-two-and-two"])
def test_a_job_on_several_nodes_qualifies_only_when_squeue_places_its_gpus(tmp_path, cluster,
                                                                           live, qualifies,
                                                                           said):
    cluster["live"] = live
    series = _series([("7", "0", 0, "n1"), ("7", "1", 0, "n1"), ("7", "0", 0, "n2"),
                      ("7", "1", 0, "n2")])
    record = _verified(tmp_path, cluster, series, _Held(gpus=4, nodelist="n1,n2", nodes="2"))
    assert record["qualified"] is qualifies and said in record["idle_evidence"]


def test_a_mig_device_in_the_series_keeps_the_job_unconfirmed(tmp_path, cluster):
    series = _series([("7", "0", 0, "n1", "MIG-1a2b"), ("7", "1", 0, "n1", "GPU-whole")])
    record = _verified(tmp_path, cluster, series, _Held(gpu_model=""))
    assert record["qualified"] is False and "MIG device MIG-1a2b" in record["idle_evidence"]


@pytest.mark.parametrize("detail,said", [
    ("gpu:h100:2(IDX:0-1),shard:h100:2(2/4,0/4)", "gres/shard"),
    ("gpu:nvidia_a100_1g.10gb:2(IDX:0-1)", "MIG slices"),
], ids=["shard", "mig-type"])
def test_what_only_squeue_names_still_keeps_the_job_unconfirmed(tmp_path, cluster, detail,
                                                                said):
    cluster["live"] = _placed(detail, nodelist="n1")
    series = _series([("7", "0", 0), ("7", "1", 0)])
    record = _verified(tmp_path, cluster, series, _Held(gpu_model=""))
    assert record["qualified"] is False and said in record["idle_evidence"]


def test_the_re_measurement_refuses_series_crowded_onto_one_node(tmp_path, cluster):
    cluster["live"] = _placed("gpu:h100:1(IDX:0)", "gpu:h100:1(IDX:0)")
    cluster["series"] = _series([("7", "0", 0, "n1"), ("7", "1", 0, "n1")])
    cluster["held"] = {"7": _Held(gpus=2, nodelist="n1,n2", nodes="2")}
    reason = sweep.recheck(_observed(), ["wasteful"], _plan(tmp_path))
    assert "covers 2 GPU(s) on n1" in reason


def test_silent_nodes_are_gpu_nodes_with_no_metric_from_any_job():
    class Unit:
        def __init__(self, nodes, means):
            self.found, self.means = {"nodes": nodes}, means

    identity = {"1": {"gres": "gpu:4", "node": "n[1-3]"}, "2": {"gres": "", "node": "c1"}}
    assert sweep.silent_nodes_of([Unit(["n1"], {"GPU%": 0.0}), Unit(["n2"], {})],
                                 identity, 5.0) == (["n2", "n3"], 3, 0)


def test_every_silent_node_is_kept_for_the_kill_stage(tmp_path, monkeypatch):
    names = ["n%04d" % i for i in range(250)]
    identity = {str(i): {"jobid": str(i), "gres": "gpu:1", "node": name}
                for i, name in enumerate(names)}
    monkeypatch.setattr(sweep, "identities_for", lambda partition, plan: (identity, True))
    monkeypatch.setattr(sweep, "sweep_partition", lambda *args: [])
    monkeypatch.setattr(sweep, "verify_all", lambda *args: [])
    monkeypatch.setattr(sweep.disruption, "snapshot", lambda *args, **kwargs: {})
    monkeypatch.setattr(sweep.storage_health, "snapshot", lambda *args, **kwargs: {})
    monkeypatch.setattr(sweep.status_page, "snapshot", lambda *args, **kwargs: {})
    monkeypatch.setattr(sweep.health_gate, "bounds_for",
                        lambda partition: health_gate.HealthBounds())
    _status, _records, health = sweep.measure_partition("gpu", _plan(tmp_path))
    assert health["silent_nodes"] == names and health["silent_node_count"] == 250


DISRUPTION_SNAPSHOT = disruption.snapshot

NODE_RECORDS = "".join(
    "NodeName=%s State=%s BootTime=2026-01-01T00:00:00 SlurmdStartTime=2026-01-01T00:00:00\n"
    % one for one in (("n1", "MIXED"), ("n2", "IDLE+DRAIN"), ("n3", "MIXED"), ("n4", "MIXED")))


def _slurm_answers(drained_at):
    """The answers of Slurm to the sweep's node checks: n1 to n4, n2 drained at ``drained_at``."""
    event = "n2|%s|Unknown|DRAIN\n" % time.strftime("%Y-%m-%dT%H:%M:%S",
                                                     time.localtime(drained_at))

    def answer(cmd, *args, **kwargs):
        if cmd[0] == "sinfo":
            return ("n1|mix|none\nn2|drain|NHC\nn3|mix|none\nn4|mix|none\n"
                    if "%N|%t|%E" in cmd else "n1\nn2\nn3\nn4\n")
        if cmd[0] == "sacctmgr":
            return event
        if cmd[0] == "sdiag":
            return "Agent queue size: 0\nLast cycle: 1000\n"
        if "ping" in cmd:
            return "Slurmctld(primary) at head is UP\n"
        if "reservation" in cmd:
            return "No reservations in the system\n"
        return NODE_RECORDS

    return answer


def _swept_partition(tmp_path, cluster, monkeypatch):
    """The snapshot and the observations a sweep writes of a partition with an idle job (7), a
    busy one (8), one with a dark GPU and no allocation (9), one with idle GPUs and a busy CPU
    (10), and one with no series (11), whose node n3 is silent; n2 of n1 to n4 drained."""
    monkeypatch.setattr(sweep.disruption, "snapshot", DISRUPTION_SNAPSHOT)
    monkeypatch.setattr(sweep.disruption, "run_capture", _slurm_answers(time.time() - 3600))
    cluster["series"] = (_series([("7", "0", 0, "n1"), ("7", "1", 0, "n1"), ("8", "0", 200, "n4")])
                         + _powered(("9", "n4", "1", "0.0"))
                         + _series([("10", "2", 0, "n1")], cpu=lambda node, index: "95.0"))
    cluster["held"] = {"7": _Held(), "8": _Held(gpus=1, nodelist="n4"), "10": _Held(gpus=1)}
    cluster["identity"] = {jobid: {"jobid": jobid, "name": "train", "user": "alice",
                                   "account": "lab", "gres": "gpu:1", "node": node}
                           for jobid, node in (("7", "n1"), ("8", "n4"), ("9", "n4"), ("10", "n1"),
                                               ("11", "n3"))}
    assert sweep.sweep_one_partition("gpu", _plan(tmp_path)) == 0
    health = json.loads((tmp_path / "out" / "idle_gpu.health.json").read_text())
    return health, list(_records(tmp_path).values())


def test_a_swept_snapshot_holds_its_counts_in_step(tmp_path, cluster, monkeypatch):
    health, _observed = _swept_partition(tmp_path, cluster, monkeypatch)
    assert health_gate.malformed(health) == []
    assert [health[key] for key in (
        "slurm_jobs", "classified_jobs", "measured_jobs", "wasteful_jobs", "qualified_jobs",
        "gpu_wasteful_jobs", "gpu_qualified_jobs", "either_qualified_jobs", "unexpanded_jobs",
    )] == [5, 4, 4, 2, 1, 3, 2, 2, 0]
    assert [health[key] for key in (
        "power_gpus", "zero_power_gpus", "partition_nodes", "disrupted_nodes", "nodes_now_total",
        "unhealthy_nodes_now", "nodes_with_jobs", "silent_node_count",
    )] == [5, 1, 4, 1, 4, 1, 3, 1]
    assert (list(health["problem_nodes"]), health["silent_nodes"]) == (["n2"], ["n3"])


@pytest.mark.parametrize("labels,confirmed", [
    (["wasteful"], ["7"]), (["gpu-wasteful"], ["10", "7"]),
    (["wasteful", "gpu-wasteful"], ["10", "7"]),
], ids=["wasteful", "gpu-wasteful", "both"])
def test_a_swept_snapshot_counts_the_confirmed_jobs_its_observations_hold(
        tmp_path, cluster, monkeypatch, labels, confirmed):
    health, observed = _swept_partition(tmp_path, cluster, monkeypatch)
    held = sorted(r["jobid"] for r in observed if any(r[QUALIFIER[name]] for name in labels))
    assert held == confirmed
    assert health[health_gate.counter_for(labels)] == len(confirmed)
    assert kill_jobs.uncounted(observed, health, labels) is None


_SILENT_NODES_PAST_A_HUNG_SCONTROL = textwrap.dedent("""
    import json
    import sys
    import time

    from sgpu.scope import config as jconfig
    from sgpu.scope import slurm
    from sgpu.scope.config import Thresholds
    from sgpu.sweep import health_gate, sweep

    assert slurm._expand_ranges(sys.argv[1]) is None


    class Unit:
        label = gpu_label = "inefficient"
        found = {"nodes": ["n5"], "user": "alice"}
        means = {"GPU%": 50.0}


    class Args:
        dry_run = False
        no_write = False


    cfg = jconfig.Config(prometheus_url=None, sampling_period=60,
                         sampling_period_explicit=False, site_prom_config_path=None,
                         thresholds=Thresholds(),
                         defaults=jconfig.Defaults(workers=1, timeout=1.0))
    identity = {"1": {"jobid": "1", "gres": "gpu:4", "node": sys.argv[1]},
                "2": {"jobid": "2", "gres": "gpu:1", "node": "n5"}}
    sweep.identities_for = lambda partition, plan: (identity, True)
    sweep.sweep_partition = lambda *args: [Unit()]
    sweep.verify_all = lambda *args: []
    sweep.disruption.snapshot = lambda *args, **kwargs: {}
    sweep.storage_health.snapshot = lambda *args, **kwargs: {}
    sweep.status_page.snapshot = lambda *args, **kwargs: {}
    sweep.health_gate.bounds_for = lambda partition: sweep.health_gate.HealthBounds()
    plan = sweep.plan_for(sweep.Settings(partitions=("gpu",), window="180m"), Args(), cfg)
    started = time.monotonic()
    _status, _records, health = sweep.measure_partition("gpu", plan)
    took = time.monotonic() - started
    _healthy, reasons, _notes = health_gate.judge(health, health_gate.HealthBounds())
    print(json.dumps({"busy": health["nodes_with_jobs"], "silent": health["silent_nodes"],
                      "unexpanded": health["unexpanded_jobs"], "took": took,
                      "reasons": [r for r in reasons if "node lists" in r]}))
""")


@pytest.mark.parametrize("scontrol", ["exec sleep 60", "exit 1"], ids=["hangs", "fails"])
def test_a_node_list_scontrol_cannot_expand_makes_the_silent_node_check_refuse(tmp_path,
                                                                             scontrol):
    """A node list only scontrol can expand, an scontrol that hangs or fails, a 1 s timeout.

    The other job's node reports metrics, so the share alone would pass. It runs in a child
    process, as the test guards refuse any scontrol in this one. The 20 s limit on the child
    is the deadline that does not depend on the code under test.
    """
    found = tmp_path / "bin"
    found.mkdir()
    fake = found / "scontrol"
    fake.write_text("#!/bin/sh\n%s\n" % scontrol)
    fake.chmod(0o755)
    src = str(pathlib.Path(sweep.__file__).resolve().parents[2])
    env = child_env.environment(first=[found], PYTHONPATH=os.pathsep.join(
        [src] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])))
    done = subprocess.run([sys.executable, "-c", _SILENT_NODES_PAST_A_HUNG_SCONTROL,
                           "n[1-2]x[3-4]"],
                          capture_output=True, text=True, timeout=20, env=env)
    assert done.returncode == 0, done.stderr
    answer = json.loads(done.stdout)
    assert (answer["busy"], answer["silent"], answer["unexpanded"]) == (1, [], 1)
    assert answer["reasons"] == ["the node lists of 1 GPU job(s) could not be expanded "
                                 "(scontrol failed or timed out), so silent nodes cannot be "
                                 "counted"]
    assert answer["took"] < 10


def _powered(*cards, samples=200):
    """Typed rows for each (jobid, node, gpu, watts): an idle GPU that draws ``watts``."""
    end = int(time.time()) - 30
    return [{"JOBID": jobid, "USER": "alice", "EPOCH": end - (samples - 1 - index) * STEP,
             "TIME": "t", "NODE": node, "GPU": gpu, "MODEL": "NVIDIA H100",
             "UUID": "GPU-%s-%s" % (node, gpu), "GPU%": 0.0, "POWER_W": float(watts),
             "CPU%": 1.0}
            for jobid, node, gpu, watts in cards for index in range(samples)]


def _swept_health(tmp_path, cluster, series, held):
    cluster["series"] = series
    cluster["held"] = held
    cluster["identity"] = _identity(*held)
    sweep.sweep_one_partition("gpu", _plan(tmp_path))
    health = json.loads((tmp_path / "out" / "idle_gpu.health.json").read_text())
    _healthy, reasons, _notes = health_gate.judge(health, health_gate.HealthBounds())
    return health, [reason for reason in reasons if "draw under" in reason]


def test_the_dark_share_counts_gpus_not_jobs(tmp_path, cluster):
    dark = [("7", "n1", str(gpu), "0.0") for gpu in range(8)]
    health, dark_reasons = _swept_health(
        tmp_path, cluster, _powered(*dark, ("8", "n2", "0", "60.0")),
        {"7": _Held(gpus=8), "8": _Held(gpus=1, nodelist="n2")})
    assert (health["power_gpus"], health["zero_power_gpus"]) == (9, 8)
    assert dark_reasons == ["8 of 9 GPUs draw under 5 W (89%, allowed 50%); an idle GPU "
                            "still draws idle power, so this reads as an exporter fault"]


def test_a_job_mean_does_not_hide_its_dark_gpus(tmp_path, cluster):
    job = [("7", "n1", "0", "400.0")] + [("7", "n1", str(gpu), "0.0") for gpu in (1, 2, 3)]
    health, dark_reasons = _swept_health(
        tmp_path, cluster, _powered(*job, ("8", "n2", "0", "60.0")),
        {"7": _Held(gpus=4), "8": _Held(gpus=1, nodelist="n2")})
    assert health["zero_power_units"] == 0, "the job's mean is 100 W"
    assert (health["power_gpus"], health["zero_power_gpus"]) == (5, 3)
    assert dark_reasons and dark_reasons[0].startswith("3 of 5 GPUs draw under 5 W (60%")


def test_one_gpu_two_jobs_report_is_counted_once(tmp_path, cluster):
    health, dark_reasons = _swept_health(
        tmp_path, cluster,
        _powered(("7", "n1", "0", "60.0"), ("8", "n1.cluster", "0", "60.0"),
                 ("8", "n1", "1", "60.0")),
        {"7": _Held(gpus=1), "8": _Held(gpus=2)})
    assert (health["power_gpus"], health["zero_power_gpus"]) == (2, 0)
    assert dark_reasons == []
