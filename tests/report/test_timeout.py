import subprocess

import pytest

from sgpu.report import collect, settings
from sgpu.scope import prometheus
from sgpu.scope import select as select_mod

SQUEUE_LINE = "7|7|alice|node01|users|gres/gpu:1|8|2026-01-01T00:00:00|lab|gpu|train\n"


class _Slurm:
    """Every Slurm command, answered at once; ``waits`` holds the limit each one was given."""

    def __init__(self):
        self.waits = []

    def popen(self, cmd, *args, **kwargs):
        slurm = self

        class Done:
            pid = 0
            returncode = 0

            def communicate(self, timeout=None):
                slurm.waits.append((cmd[0], timeout))
                return (SQUEUE_LINE if cmd[0] == "squeue" else ""), ""

        return Done()


class _NoSamples:
    sampling_period = 60

    def query(self, query, at, timeout=None):
        return []

    def query_range(self, query, start, end, step, timeout=None):
        return []


def _measure(monkeypatch, tmp_path, flag, configured):
    path = tmp_path / "scope.toml"
    path.write_text('[prometheus]\nurl = "http://127.0.0.1:9"\n\n'
                    "[defaults]\ntimeout = %s\n" % configured)
    slurm = _Slurm()
    limits = []

    def client(cfg, timeout):
        limits.append(prometheus.client_from_config(cfg, timeout).timeout)
        return _NoSamples()

    monkeypatch.setattr(subprocess, "Popen", slurm.popen)
    monkeypatch.setattr(select_mod, "client_from_config", client)
    collect.measure(settings.Selection(mode="running", explicit_mode=True, user="alice",
                                       data="full", timeout=flag), config_path=str(path))
    return slurm.waits, limits


@pytest.mark.parametrize("flag,configured,slurm_limit,prometheus_limit", [
    (None, 17, 17.0, 17.0),
    (None, 0, None, 60.0),
    (0, 17, None, 17.0),
    (5, 17, 5.0, 5.0),
])
def test_each_slurm_and_prometheus_call_has_the_limit_the_help_promises(
        monkeypatch, tmp_path, flag, configured, slurm_limit, prometheus_limit):
    waits, limits = _measure(monkeypatch, tmp_path, flag, configured)
    assert [name for name, _ in waits].count("squeue") == 2, waits
    assert {limit for _, limit in waits} == {slurm_limit}, waits
    assert limits and set(limits) == {prometheus_limit}, limits


def test_a_negative_timeout_is_refused_before_anything_is_measured(monkeypatch, capsys):
    from sgpu.report import cli

    asked = []
    monkeypatch.setattr(collect, "measure",
                        lambda selection, config_path=None: asked.append(selection))
    assert cli.main(["-j", "7", "--timeout", "-5"]) == 2
    assert ("sgpu report: error: --timeout cannot be negative; 0 removes the limit on the "
            "Slurm commands") in capsys.readouterr().err
    assert asked == []


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_a_timeout_that_is_not_finite_is_refused_before_anything_is_measured(
        monkeypatch, capsys, value):
    from sgpu.report import cli

    asked = []
    monkeypatch.setattr(collect, "measure",
                        lambda selection, config_path=None: asked.append(selection))
    assert cli.main(["-j", "7", "--timeout=%s" % value]) == 2
    assert ("sgpu report: error: --timeout must be a finite number of seconds, not %s"
            % float(value)) in capsys.readouterr().err
    assert asked == []


def test_a_zero_timeout_is_accepted():
    from sgpu.report import cli

    selection, _note = cli._selection(cli._parser().parse_args(["-j", "7", "--timeout", "0"]))
    assert selection.timeout == 0
