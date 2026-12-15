from sgpu.scope import config as jconfig
from sgpu.scope.config import Thresholds
from sgpu.sweep import preflight

CARD = [{"metric": {"UUID": "GPU-a"}, "value": [0, "1"]}]

JOIN = "nvidia_gpu_jobId"

LABELLED = 'DCGM_FI_PROF_SM_ACTIVE{hpc_job!=""}'


class _Prometheus:
    limiter = None

    def __init__(self, answers):
        self.answers, self.asked = answers, []

    def query(self, query, at, timeout=None):
        self.asked.append(query)
        return self.answers.get(query, [])


def _probe(monkeypatch, answers, **site):
    cfg = jconfig.Config(prometheus_url="http://prometheus.invalid:9090", sampling_period=60,
                         sampling_period_explicit=True, site_prom_config_path=None,
                         thresholds=Thresholds(),
                         defaults=jconfig.Defaults(workers=1, timeout=5.0),
                         site=jconfig.Site(**site))
    monkeypatch.setattr(jconfig, "_active", cfg)
    client = _Prometheus(answers)
    monkeypatch.setattr(preflight, "client_from_config", lambda cfg, timeout: client)
    return preflight.probe(cfg), client.asked


def test_a_site_whose_dcgm_series_carry_the_job_needs_no_join(monkeypatch, capsys):
    status, asked = _probe(monkeypatch, {LABELLED: CARD}, gpu_job_join="",
                           gpu_job_label="hpc_job")
    assert (status, asked) == (0, [LABELLED])
    assert ("1 cards reporting via the hpc_job label on DCGM_FI_PROF_SM_ACTIVE"
            in capsys.readouterr().out)


def test_the_job_label_stands_in_when_the_join_names_no_card(monkeypatch):
    status, asked = _probe(monkeypatch, {LABELLED: CARD}, gpu_job_label="hpc_job")
    assert (status, asked) == (0, [JOIN, LABELLED])


def test_a_join_that_names_cards_passes_as_before(monkeypatch, capsys):
    status, asked = _probe(monkeypatch, {JOIN: CARD}, gpu_job_label="hpc_job")
    assert (status, asked) == (0, [JOIN])
    assert "1 cards reporting via 'nvidia_gpu_jobId'" in capsys.readouterr().out


def test_a_site_where_no_source_names_a_card_is_refused(monkeypatch, capsys):
    status, _asked = _probe(monkeypatch, {}, gpu_job_label="hpc_job")
    assert status == 1
    assert ("reachable, but 'nvidia_gpu_jobId' and the hpc_job label on "
            "DCGM_FI_PROF_SM_ACTIVE returned no series" in capsys.readouterr().err)


def test_a_site_with_no_join_and_no_job_label_is_refused(monkeypatch, capsys):
    status, asked = _probe(monkeypatch, {}, gpu_job_join="")
    assert (status, asked) == (1, [])
    assert "no job join or job label is configured" in capsys.readouterr().err
