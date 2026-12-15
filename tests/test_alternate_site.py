"""A second, synthetic site, unlike both example profiles, run offline through two operations."""
import json
import re
import sqlite3
import time
import types
from contextlib import closing

import pytest

from sgpu.scope import config as scope_config
from sgpu.scope import running, slurm
from sgpu.scope.prometheus import PrometheusClient
from sgpu.store import cli as store_cli
from sgpu.sweep import cli as sweep_cli
from sgpu.sweep import disruption, operator_gate
from sgpu.sweep import settings as sweep_settings

ENDPOINT = "https://metrics.othersite.test:9443/prometheus"
KNOWN_PARTITIONS = ("a100", "a100_long", "gpu", "gpu_test")
CARD = {"UUID": "GPU-othersite-0", "instance": "a100n07.othersite.test:9400", "gpu": "0",
        "modelName": "NVIDIA A100-SXM4-80GB"}
JOIN = {"uuid": "GPU-othersite-0", "minor_number": "0",
        "instance": "a100n07.othersite.test:9400", "name": "NVIDIA A100-SXM4-80GB"}
HOST = {"instance": "a100n07.othersite.test:9100"}
RUNNING_JOB = "5151"
DEFAULT_LABELS = ("nvidia_gpu_jobId", "jobid=", "step=''", "task=''")
RUN_START = 1_785_542_400 + 3600
RUN_END = RUN_START + 7200

SCOPE = """\
[prometheus]
url = "%(endpoint)s"
sampling_period = 30

[site]
host_label = "instance"
jobid_label = "slurm_job"
gpu_job_join = "gpu_job"
cgroup_selector = "container=''"
cluster_label = ""

[[store.location]]
path = "%(archive)s"
access = "read-write"
"""

STORE = """\
[store]
collect_to = "%(archive)s"
parts_to = "%(parts)s"
backfill_to = "%(backfill)s"
partitions = ["a100*"]
"""

SWEEP = """\
[sweep]
partitions = ["a100", "a100_long"]
window = "3h"

[paths]
base = "%(rounds)s"
db = "%(db)s"
"""

HEALTH = """\
[health]
storage_paths = ["%(scratch)s"]
storage_script = "storage-check.sh"
storage_timeout_s = 30
"""

STORAGE_CHECK = '#!/bin/bash\nprintf "%%s\\n" "$*" >> "%(checked)s"\n'


class _Answer:
    def __init__(self, result, url):
        self.result = result
        self.kind = "matrix" if url.endswith("/query_range") else "vector"

    def json(self):
        return {"status": "success", "data": {"resultType": self.kind, "result": self.result}}


SELECTOR = re.compile(r"([A-Za-z_:][A-Za-z0-9_:]*)?\{([^{}]*)\}")
MATCHER = re.compile(r"""\s*([A-Za-z_][A-Za-z0-9_]*)\s*(=~|!~|!=|=)\s*(?:"([^"]*)"|'([^']*)')\s*,?""")


def _published(name: str) -> list:
    """The label sets this site's exporters publish under a series name. None has a cluster."""
    if name == "gpu_job" or (name.startswith("nvidia_gpu_") and name != "nvidia_gpu_jobId"):
        return [JOIN]
    if name.startswith("DCGM_FI_"):
        return [CARD]
    if name.startswith("cgroup_"):
        return [dict(HOST, slurm_job=job) for job in ("4242", RUNNING_JOB)]
    return []


def _holds(labels: dict, label: str, op: str, value: str) -> bool:
    have = labels.get(label, "")
    if op in ("=", "!="):
        return (have == value) == (op == "=")
    return (re.fullmatch(value, have) is not None) == (op == "=~")


def _selected(query: str) -> bool:
    """Whether every selector in the query matches a series this site publishes, label by label."""
    for name, body in SELECTOR.findall(query):
        assert not MATCHER.sub("", body).strip(), "the fake cannot read {%s}" % body
        matchers = [(label, op, double or single)
                    for label, op, double, single in MATCHER.findall(body)]
        names = [name] if name else [each for label, _op, value in matchers
                                     if label == "__name__"
                                     for each in value.strip("^$()").split("|")]
        rest = [matcher for matcher in matchers if matcher[0] != "__name__"]
        if not any(all(_holds(labels, *matcher) for matcher in rest)
                   for each in names for labels in _published(each)):
            return False
    return True


def _series(path, params):
    """One card for the run, labeled as this site labels it, for a query whose labels it carries.

    A range reads 50 at every step, or 0.5 for a profiling metric, which is a ratio: 50% too.
    """
    query = params.get("query", "")
    if not _selected(query):
        return []
    if path.endswith("query_range"):
        stamps = range(int(params["start"]), int(params["end"]) + 1, int(params["step"]))
        reading = "0.5" if "DCGM_FI_PROF_" in query else "50"
        return [{"metric": dict(CARD), "values": [[t, reading] for t in stamps]}]
    if "timestamp(" in query:
        return [{"metric": dict(JOIN), "value": [params["time"], str(params["time"])]}]
    if query == "gpu_job":
        return [{"metric": dict(JOIN), "value": [params["time"], RUNNING_JOB]}]
    return []


class _Session:
    def __init__(self, site):
        self.site = site

    def get(self, url, params=None, timeout=None):
        self.site.http.append((url, params.get("query", ""), params.get("step")))
        return _Answer(_series(url, params), url)


def _local(epoch: int) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(epoch))


def _sacct_row() -> str:
    fields = dict.fromkeys(slurm.FETCH_FIELDS.split(","), "")
    fields.update(JobID="4242", State="COMPLETED", JobName="train", Elapsed="02:00:00",
                  NNodes="1", AllocTRES="gres/gpu=1", Start=_local(RUN_START),
                  End=_local(RUN_END), JobIDRaw="4242", Cluster="othersite", User="carol",
                  Account="vision", Partition="a100", NodeList="a100n07")
    return slurm.FETCH_DELIMITER.join(fields.values())


def _squeue_row(partition: str) -> str:
    """The one running GPU job, on a100 only, started long enough ago to be swept."""
    if partition != "a100":
        return ""
    started = _local(int(time.time()) - 5 * 3600)
    return "|".join((RUNNING_JOB, RUNNING_JOB, "dave", "a100n07", "vision",
                     "gres/gpu:a100:1", "16", started, "vision", "a100", "finetune")) + "\n"


def _slurm_answer(cmd: list) -> str:
    name = cmd[0]
    if name == "squeue" and "-p" in cmd:
        return _squeue_row(cmd[cmd.index("-p") + 1])
    if name == "sinfo" and "%R" in cmd:
        return "\n".join(KNOWN_PARTITIONS) + "\n"
    if name == "sinfo":
        return "a100n07|idle|none\n" if "%N|%t|%E" in cmd else "a100n07\n"
    if name == "sacct" and "-r" in cmd:
        began, ended = cmd[cmd.index("-S") + 1], cmd[cmd.index("-E") + 1]
        return _sacct_row() + "\n" if began <= _local(RUN_END) <= ended else ""
    if cmd[:2] == ["scontrol", "ping"]:
        return "Slurmctld(primary) at ctl01 is UP\n"
    if name == "scontrol" and "reservation" in cmd:
        return "No reservations in the system\n"
    return ""


@pytest.fixture
def othersite(tmp_path, monkeypatch):
    """The alternate site's files, its fake Slurm and Prometheus, and a working directory."""
    root = tmp_path / "othersite"
    site = types.SimpleNamespace(
        etc=root / "etc", archive=root / "archive", parts=root / "parts",
        backfill=root / "backfill", rounds=root / "rounds",
        db=root / "db" / "observations.sqlite3", scratch=root / "scratch",
        checked=root / "storage-checked", work=tmp_path / "work", slurm=[], http=[])
    for directory in (site.etc, site.archive, site.scratch, site.work, site.db.parent):
        directory.mkdir(parents=True)
    values = {name: str(value) for name, value in vars(site).items()
              if not isinstance(value, list)}
    values["endpoint"] = ENDPOINT
    for name, text in (("scope.toml", SCOPE), ("store.toml", STORE), ("sweep.toml", SWEEP),
                       ("sweep-health-gate.toml", HEALTH)):
        (site.etc / name).write_text(text % values)
    script = site.etc / "storage-check.sh"
    script.write_text(STORAGE_CHECK % values)
    script.chmod(0o755)
    for name, file in (("SGPU_SCOPE_CONFIG", "scope.toml"), ("SGPU_STORE_CONFIG", "store.toml"),
                       ("SGPU_SWEEP_CONFIG", "sweep.toml"),
                       ("SGPU_SWEEP_HEALTH_CONFIG", "sweep-health-gate.toml")):
        monkeypatch.setenv(name, str(site.etc / file))
    monkeypatch.setattr(scope_config, "_active", None)
    monkeypatch.setattr(scope_config, "_discover_site_jobstats_dir", lambda: None)
    sweep_settings._CONFIG_CACHE.clear()
    monkeypatch.setattr(PrometheusClient, "_make_session", lambda self: _Session(site))

    def run_capture(cmd, timeout, what, soft=False):
        site.slurm.append(list(cmd))
        return _slurm_answer(list(cmd))

    for module in (slurm, running, disruption):
        monkeypatch.setattr(module, "run_capture", run_capture)
    monkeypatch.setattr(operator_gate, "admin_level",
                        lambda user, timeout=5.0: ("Operator", ""))
    monkeypatch.chdir(site.work)
    return site


def _queries(site) -> list[str]:
    return [query for _url, query, _step in site.http]


def test_the_collector_queries_and_archives_the_alternate_site(othersite, capsys):
    assert store_cli.main(["collect", "--month", "2026-08"]) == 0, capsys.readouterr().err

    assert ["sinfo", "-h", "-o", "%R"] in othersite.slurm
    asked = {tuple(cmd[cmd.index("-r") + 1].split(",")) for cmd in othersite.slurm
             if cmd[0] == "sacct"}
    assert asked == {("a100", "a100_long")}, othersite.slurm

    assert othersite.http and all(url.startswith(ENDPOINT + "/api/v1/")
                                  for url, _query, _step in othersite.http)
    queries = _queries(othersite)
    assert any("timestamp(gpu_job{} == 4242)" in q for q in queries), queries[:3]
    assert not [q for q in queries if "slurm_cluster" in q]
    host = [q for q in queries if "cgroup" in q or "slurm_job" in q or "container" in q]
    assert any("slurm_job" in q and "4242" in q and "container=''" in q for q in host), host
    assert not [q for q in queries if any(label in q for label in DEFAULT_LABELS)]

    shard = othersite.archive / "series-2026-08.sqlite3"
    with closing(sqlite3.connect(str(shard))) as db, db:
        nodes = {row[0] for row in db.execute("SELECT node FROM archived_gpus")}
    assert nodes == {"a100n07.othersite.test"}, "the card's node is read from instance"
    assert sorted(p.name for p in othersite.work.iterdir()) == []


def test_the_fake_backend_answers_only_the_labels_its_series_carry():
    def answered(selector):
        query = "max_over_time(timestamp(%s == 4242)[7200s:])" % selector
        return bool(_series("/api/v1/query", {"query": query, "time": 1}))

    for right in ("gpu_job{}", 'gpu_job{uuid=~"^(GPU-othersite-0)$"}',
                  "gpu_job{slurm_cluster=''}", "gpu_job{instance!='elsewhere:9400'}"):
        assert answered(right), right
    for wrong in ("gpu_job{slurm_cluster='othersite'}", "gpu_job{uuid='GPU-elsewhere'}",
                  "gpu_job{instance!~'a100n07.*'}", "nvidia_gpu_jobId{}",
                  "cgroup_cpus{slurm_job='4242',container='',step='0'}"):
        assert not answered(wrong), wrong


def test_a_cluster_label_the_exporter_lacks_fails_the_run_and_leaves_it_due(
        othersite, monkeypatch, capsys):
    scope = othersite.etc / "scope.toml"
    configured = scope.read_text()
    scope.write_text(configured.replace('cluster_label = ""\n', ""))
    assert store_cli.main(["collect", "--month", "2026-08"]) == 1
    err = capsys.readouterr().err
    assert "job 4242 not collected" in err and "[site] cluster_label" in err, err
    assert "slurm_cluster='othersite'" in err, err
    assert any("gpu_job{slurm_cluster='othersite'} == 4242" in q for q in _queries(othersite))
    shard = othersite.archive / "series-2026-08.sqlite3"
    with closing(sqlite3.connect(str(shard))) as db, db:
        assert db.execute("SELECT COUNT(*) FROM archived_jobs").fetchone() == (0,)

    scope.write_text(configured)
    monkeypatch.setattr(scope_config, "_active", None)
    assert store_cli.main(["collect", "--month", "2026-08"]) == 0, capsys.readouterr().err
    with closing(sqlite3.connect(str(shard))) as db, db:
        nodes = {row[0] for row in db.execute("SELECT node FROM archived_gpus")}
    assert nodes == {"a100n07.othersite.test"}


def test_a_sweep_round_measures_checks_and_writes_where_the_alternate_site_says(
        othersite, capsys):
    assert sweep_cli.main(["run", "--sweep"]) == 0, capsys.readouterr().err

    squeued = {cmd[cmd.index("-p") + 1] for cmd in othersite.slurm
               if cmd[0] == "squeue" and "-p" in cmd}
    sinfo = {cmd[cmd.index("-p") + 1] for cmd in othersite.slurm
             if cmd[0] == "sinfo" and "-p" in cmd}
    assert squeued == sinfo == {"a100", "a100_long"}, othersite.slurm

    assert (ENDPOINT + "/api/v1/query", "gpu_job", None) in othersite.http, othersite.http
    assert not [q for q in _queries(othersite) if any(label in q for label in DEFAULT_LABELS)]
    ranged = [(url, query, step) for url, query, step in othersite.http
              if url.endswith("/query_range")]
    assert ranged and {url for url, _query, _step in ranged} == {ENDPOINT + "/api/v1/query_range"}
    assert all('UUID=~"^(GPU-othersite-0)$"' in query for _url, query, _step in ranged), ranged
    assert {int(step) for _url, _query, step in ranged} == {30}, "not the site's scrape interval"

    checked = othersite.checked.read_text().splitlines()
    assert checked and all(line.startswith("-f %s " % othersite.scratch) for line in checked)

    for partition in ("a100", "a100_long"):
        written = sorted(othersite.rounds.glob("idle_%s.health.json*" % partition))
        assert [p.name for p in written] == ["idle_%s.health.json.last" % partition]
        health = json.loads(written[0].read_text())
        assert health["partition"] == partition
        assert list(health["storage_status"]) == [str(othersite.scratch)]
        assert health["measured_jobs"] == (1 if partition == "a100" else 0), health
    with closing(sqlite3.connect(str(othersite.db))) as db, db:
        loaded = {row[0] for row in db.execute("SELECT partition FROM sweep_health")}
    assert loaded == {"a100", "a100_long"}
    assert sorted(p.name for p in othersite.work.iterdir()) == []
