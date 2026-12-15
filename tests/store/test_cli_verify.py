import types

import pytest

from sgpu.scope import config as jconfig
from sgpu.store import cli, settings


class _Record:
    def __init__(self, jobid):
        self.jobid = jobid
        self.start, self.end = 1_000_000, 1_003_600


class _Series:
    def __init__(self, gpu, host=None):
        self.gpu, self.host = gpu, host or {}


class _Figures:
    def __init__(self, overall):
        self.overall = overall


class _Sides:
    def __init__(self):
        self.sacct, self.live, self.held = {}, {}, {}
        self.live_figures, self.held_figures = {}, {}
        self.opened, self.periods, self.closed = [], [], 0
        self.steps = {"held": [], "live": []}


@pytest.fixture
def sides(monkeypatch):
    """The live endpoint and the archive, each answering from a table the test fills in."""
    state = _Sides()

    class Archive:
        def __init__(self, roots, **options):
            state.opened.append(list(roots))
            state.periods.append(options.get("sampling_period"))

        def series(self, record, specs, host_specs, window, step):
            state.steps["held"].append(step)
            return state.held.get(record.jobid)

        def close(self):
            state.closed += 1

        def summary(self, records, specs):
            return {r.jobid: _Figures(state.held_figures[r.jobid]) for r in records
                    if r.jobid in state.held_figures}

    def finished_gpu(jobids, records, specs, client, timeout, step=None, with_host=False,
                     host_specs=()):
        state.steps["live"].append(step)
        return iter([state.live[j] for j in jobids if j in state.live])

    def dcgm_for_job(record, specs, client, timeout):
        return _Figures(state.live_figures.get(record.jobid, {}))

    monkeypatch.setattr("sgpu.scope.sources.StoreBackend", Archive)
    monkeypatch.setattr("sgpu.scope.prometheus.client_from_config",
                        lambda cfg, timeout: types.SimpleNamespace(sampling_period=60))
    monkeypatch.setattr("sgpu.scope.slurm.fetch",
                        lambda jobids, timeout: {j: state.sacct[j] for j in jobids
                                                 if j in state.sacct})
    monkeypatch.setattr("sgpu.scope.timeseries.finished_gpu", finished_gpu)
    monkeypatch.setattr("sgpu.scope.dcgm.dcgm_for_job", dcgm_for_job)
    return state


def _both(sides, jobid, live, held):
    sides.sacct[jobid] = _Record(jobid)
    sides.live[jobid] = _Series(live)
    sides.held[jobid] = _Series(held)


def _line_for(out, jobid):
    return next(line.split() for line in out.splitlines() if line.split()[:1] == [jobid])


SAMPLES = {"GPU-a": {100: {"SM_ACT%": 10.0}, 160: {"SM_ACT%": 20.0}}}

INF = float("inf")
NAN = float("nan")


def test_an_archive_that_matches_a_live_fetch_passes(tmp_path, sides, capsys):
    _both(sides, "41", SAMPLES, SAMPLES)
    assert cli.main(["verify", "41", "--store", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert _line_for(out, "41") == ["41", "2", "compared", "0", "differ", "0", "live-only",
                                    "0", "store-only", "ok"]
    assert "2 value(s) compared, 0 differ" in out
    assert "the archive agrees with a live fetch" in out
    assert sides.opened == [[str(tmp_path)]]


def test_a_value_the_archive_holds_wrongly_fails_and_is_named(tmp_path, sides, capsys):
    _both(sides, "41", {"GPU-a": {100: {"SM_ACT%": 10.0}}}, {"GPU-a": {100: {"SM_ACT%": 99.0}}})
    assert cli.main(["verify", "41", "--store", str(tmp_path)]) == 1
    said = capsys.readouterr()
    assert "first difference: GPU-a SM_ACT% at 100, live 10, stored 99" in said.out
    assert "DISAGREES" in said.err


def test_a_sample_only_the_archive_holds_is_a_fault(tmp_path, sides, capsys):
    _both(sides, "41", {"GPU-a": {100: {"SM_ACT%": 1.0}}},
          {"GPU-a": {100: {"SM_ACT%": 1.0}, 160: {"SM_ACT%": 2.0}}})
    assert cli.main(["verify", "41", "--store", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "1 sample(s) the endpoint does not have" in out
    assert _line_for(out, "41")[-1] == "FAIL"


def test_samples_the_endpoint_has_for_a_run_the_archive_holds_as_empty_fail(
        tmp_path, sides, capsys):
    _both(sides, "41", SAMPLES, {})
    assert cli.main(["verify", "41", "--store", str(tmp_path)]) == 1
    assert _line_for(capsys.readouterr().out, "41") == [
        "41", "0", "compared", "0", "differ", "2", "live-only", "0", "store-only", "FAIL"]


def test_host_samples_are_compared_alongside_the_gpu_ones(tmp_path, sides, capsys):
    sides.sacct["41"] = _Record("41")
    sides.live["41"] = _Series(SAMPLES, host={"n1": {100: {"CPU%": 50.0}}})
    sides.held["41"] = _Series(SAMPLES, host={"n1": {100: {"CPU%": 50.0}}})
    assert cli.main(["verify", "41", "--store", str(tmp_path)]) == 0
    assert "3 value(s) compared, 0 differ" in capsys.readouterr().out


def test_jobs_that_cannot_be_compared_say_why_and_nothing_compared_is_not_a_pass(
        tmp_path, sides, capsys):
    sides.sacct["42"] = _Record("42")
    sides.sacct["43"] = _Record("43")
    sides.held["43"] = _Series(SAMPLES)
    code = cli.main(["verify", "41", "42", "43", "--store", str(tmp_path)])
    said = capsys.readouterr()
    assert code == 1
    assert "41         not in sacct" in said.out
    assert "42         not in the archive" in said.out
    assert "43         the endpoint has no samples for it" in said.out
    assert "nothing was compared; this is not a pass" in said.err


def test_a_job_that_fails_beside_one_that_passes_fails_the_command(tmp_path, sides, capsys):
    _both(sides, "41", SAMPLES, SAMPLES)
    _both(sides, "42", SAMPLES, {})
    assert cli.main(["verify", "41", "42", "--store", str(tmp_path)]) == 1
    said = capsys.readouterr()
    assert _line_for(said.out, "41")[-1] == "ok"
    assert _line_for(said.out, "42")[-1] == "FAIL"
    assert "the archive agrees" not in said.out
    assert "1 of 2 job(s) did not pass: 42" in said.err


@pytest.mark.parametrize("missing", ["sacct", "archive", "endpoint"])
def test_a_job_that_cannot_be_compared_beside_one_that_passes_fails_the_command(
        tmp_path, sides, capsys, missing):
    _both(sides, "41", SAMPLES, SAMPLES)
    _both(sides, "42", SAMPLES, SAMPLES)
    del {"sacct": sides.sacct, "archive": sides.held, "endpoint": sides.live}[missing]["42"]
    assert cli.main(["verify", "41", "42", "--store", str(tmp_path)]) == 1
    said = capsys.readouterr()
    assert _line_for(said.out, "41")[-1] == "ok"
    assert "the archive agrees" not in said.out
    assert "1 of 2 job(s) did not pass: 42" in said.err


def test_every_job_named_passing_is_a_pass(tmp_path, sides, capsys):
    _both(sides, "41", SAMPLES, SAMPLES)
    _both(sides, "42", SAMPLES, SAMPLES)
    assert cli.main(["verify", "41", "42", "--store", str(tmp_path)]) == 0
    said = capsys.readouterr()
    assert "4 value(s) compared, 0 differ" in said.out
    assert "the archive agrees with a live fetch" in said.out
    assert "did not pass" not in said.err


def test_the_job_figures_are_checked_against_the_archive_too(tmp_path, sides, capsys):
    _both(sides, "41", SAMPLES, SAMPLES)
    sides.live_figures["41"] = {"GPU%": 50.0, "SM_ACT%": 40.0}
    sides.held_figures["41"] = {"GPU%": 50.0, "SM_ACT%": 41.0}
    assert cli.main(["verify", "41", "--store", str(tmp_path)]) == 1
    assert "4 value(s) compared, 1 differ" in capsys.readouterr().out


def test_figures_the_archive_does_not_hold_are_not_compared(tmp_path, sides, capsys):
    _both(sides, "41", SAMPLES, SAMPLES)
    sides.live_figures["41"] = {"GPU%": 50.0}
    assert cli.main(["verify", "41", "--store", str(tmp_path)]) == 0
    assert "2 value(s) compared, 0 differ" in capsys.readouterr().out


@pytest.mark.parametrize("live", [{"GPU-a": {100: {"SM_ACT%": INF}, 160: {"SM_ACT%": -INF}}},
                                  {"GPU-a": {100: {"SM_ACT%": 10.0}, 160: {"SM_ACT%": INF}}}])
def test_infinite_live_samples_cannot_make_verify_pass(tmp_path, sides, capsys, live):
    _both(sides, "41", live, SAMPLES)
    assert cli.main(["verify", "41", "--store", str(tmp_path)]) == 1
    said = capsys.readouterr()
    assert _line_for(said.out, "41")[-1] == "FAIL"
    assert "the archive agrees" not in said.out
    assert "1 of 1 job(s) did not pass: 41" in said.err


@pytest.mark.parametrize("bad", [INF, -INF])
def test_an_infinite_live_figure_cannot_make_verify_pass(tmp_path, sides, capsys, bad):
    _both(sides, "41", SAMPLES, SAMPLES)
    sides.live_figures["41"] = {"GPU%": bad}
    sides.held_figures["41"] = {"GPU%": 50.0}
    assert cli.main(["verify", "41", "--store", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "2 value(s) compared, 0 differ, 0 the endpoint had alone, 1 the archive had alone" \
        in out
    assert _line_for(out, "41")[-1] == "FAIL"


def test_a_job_with_no_finite_value_on_either_side_does_not_pass(tmp_path, sides, capsys):
    _both(sides, "41", {"GPU-a": {100: {"SM_ACT%": INF}, 160: {"SM_ACT%": -INF}}},
          {"GPU-a": {100: {"SM_ACT%": NAN}, 160: {"SM_ACT%": None}}})
    sides.live_figures["41"] = {"GPU%": INF}
    sides.held_figures["41"] = {"GPU%": NAN}
    assert cli.main(["verify", "41", "--store", str(tmp_path)]) == 1
    said = capsys.readouterr()
    assert _line_for(said.out, "41") == ["41", "0", "compared", "0", "differ", "0", "live-only",
                                         "0", "store-only", "FAIL"]
    assert "nothing was compared; this is not a pass" in said.err


@pytest.mark.parametrize("bad", [INF, -INF])
def test_a_stored_infinity_beside_agreeing_samples_fails_and_is_named_invalid(
        tmp_path, sides, capsys, bad):
    _both(sides, "41", SAMPLES, {"GPU-a": {100: {"SM_ACT%": 10.0}, 160: {"SM_ACT%": bad}}})
    assert cli.main(["verify", "41", "--store", str(tmp_path)]) == 1
    said = capsys.readouterr()
    assert _line_for(said.out, "41") == ["41", "2", "compared", "1", "differ", "0", "live-only",
                                         "0", "store-only", "FAIL"]
    assert "stored value %r for GPU-a SM_ACT%% at 160 is invalid" % bad in said.out
    assert "the archive agrees" not in said.out
    assert "1 of 1 job(s) did not pass: 41" in said.err


def test_a_stored_infinite_figure_beside_agreeing_values_fails_and_is_named_invalid(
        tmp_path, sides, capsys):
    _both(sides, "41", SAMPLES, SAMPLES)
    sides.live_figures["41"] = {"GPU%": 50.0}
    sides.held_figures["41"] = {"GPU%": INF}
    assert cli.main(["verify", "41", "--store", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "3 value(s) compared, 1 differ, 0 the endpoint had alone, 0 the archive had alone" \
        in out
    assert "stored value inf for - GPU% at - is invalid" in out


def test_without_store_verify_reads_the_configured_archive(sides, monkeypatch, capsys):
    monkeypatch.setattr(jconfig, "_active", None)
    _both(sides, "41", SAMPLES, SAMPLES)
    assert cli.main(["verify", "41"]) == 0
    assert sides.opened == [[settings.default_store_path()]]
    assert "2 value(s) compared, 0 differ" in capsys.readouterr().out


def test_the_archive_and_the_live_fetch_are_compared_at_the_archives_step(
        tmp_path, sides, monkeypatch, capsys):
    config = tmp_path / "store.toml"
    config.write_text('[store]\npartitions = ["kempner*"]\nstep = 120\n')
    monkeypatch.setenv("SGPU_STORE_CONFIG", str(config))
    _both(sides, "41", SAMPLES, SAMPLES)
    assert cli.main(["verify", "41", "--store", str(tmp_path)]) == 0
    assert sides.steps == {"held": [120], "live": [120]}, "one side read another grid"
    assert sides.periods == [120]


def test_without_a_store_step_both_sides_use_the_resolved_sampling_period(
        tmp_path, sides, monkeypatch, capsys):
    monkeypatch.setattr("sgpu.scope.prometheus.client_from_config",
                        lambda cfg, timeout: types.SimpleNamespace(sampling_period=30))
    _both(sides, "41", SAMPLES, SAMPLES)
    assert cli.main(["verify", "41", "--store", str(tmp_path)]) == 0
    assert sides.steps == {"held": [30], "live": [30]} and sides.periods == [30]


def test_the_archive_backend_is_closed_when_verify_finishes(tmp_path, sides, capsys):
    _both(sides, "41", SAMPLES, SAMPLES)
    assert cli.main(["verify", "41", "--store", str(tmp_path)]) == 0
    assert sides.closed == 1, "the archive workers outlived the command"


def test_the_archive_backend_is_closed_when_nothing_could_be_compared(tmp_path, sides, capsys):
    assert cli.main(["verify", "41", "--store", str(tmp_path)]) == 1
    assert sides.closed == 1


def test_the_archive_backend_is_closed_when_a_lookup_fails(tmp_path, sides, monkeypatch,
                                                           capsys):
    from sgpu.scope.errors import ScopeError

    def down(jobids, timeout):
        raise ScopeError("sacct timed out")

    monkeypatch.setattr("sgpu.scope.slurm.fetch", down)
    assert cli.main(["verify", "41", "--store", str(tmp_path)]) == 2
    assert "sacct timed out" in capsys.readouterr().err
    assert sides.closed == 1


def test_the_archive_backend_is_closed_when_verify_is_interrupted(tmp_path, sides, monkeypatch):
    def interrupted(jobids, timeout):
        raise KeyboardInterrupt

    monkeypatch.setattr("sgpu.scope.slurm.fetch", interrupted)
    with pytest.raises(KeyboardInterrupt):
        cli.main(["verify", "41", "--store", str(tmp_path)])
    assert sides.closed == 1
