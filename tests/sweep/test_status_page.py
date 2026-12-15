import calendar
import datetime
import http.client
import threading
import time

import pytest

from sgpu.sweep import health_gate, kill_jobs, settings, status_page
from sgpu.sweep.status_page import StatusBounds

from .conftest import judged_health, round_record

FETCH = status_page.fetch
URL = "https://status.example.org/v2/components.json"


def _at(text):
    return calendar.timegm(time.strptime(text.removesuffix("Z"), "%Y-%m-%dT%H:%M:%S"))


DOC = {"components": [
    {"name": "SLURM Scheduler - Cannon", "status": "OPERATIONAL", "group": {"name": "Cannon"}},
    {"name": "Netscratch (Global Scratch)", "status": "MAJOROUTAGE"},
    {"name": "Virtual Infrastructure - Boston", "status": "PARTIALOUTAGE"},
    {"name": "Authentication", "status": "OPERATIONAL"},
    {"name": "Authentication", "status": "PARTIALOUTAGE"},
    {"name": "Infiniband - Holyoke/MGHPCC", "status": "OPERATIONAL", "activeMaintenances": [
        {"name": "Monthly", "start": "2026-11-02T14:00:00.000Z", "end": "2026-11-02T18:00:00.000Z"}]},
    {"name": "Kempner Cluster GPU", "status": "DEGRADEDPERFORMANCE"},
]}
SUMMARY = {"activeIncidents": [
    {"name": "FASRC websites", "impact": "PARTIALOUTAGE"},
    {"name": "Git clone issue", "impact": "OPERATIONAL"}]}


def _bounds(*entries, **kw):
    kw.setdefault("url", "https://status.example.org")
    return StatusBounds(components=[e if isinstance(e, dict) else {"name": e} for e in entries],
                        **kw)


def test_components_without_a_url_are_a_config_error():
    with pytest.raises(status_page.ConfigError, match="no url"):
        status_page.listed(StatusBounds(components=[{"name": "Scheduler"}]), "gpu")


SENTINEL = "sgpu-sentinel-0451"


@pytest.mark.parametrize("url", [
    "https://ops:%s@status.example.org" % SENTINEL,
    "https://ops:part/%s@status.example.org" % SENTINEL,
    "https://%s@status.example.org" % SENTINEL,
    "ops:%s@status.example.org" % SENTINEL,
])
def test_a_status_url_with_a_credential_is_refused_without_repeating_it(url):
    with pytest.raises(status_page.ConfigError) as caught:
        StatusBounds(url=url)
    assert "must not carry a credential" in str(caught.value)
    assert SENTINEL not in str(caught.value)


@pytest.mark.parametrize("url", ["status.example.org", "ftp://status.example.org",
                                 "https://", "https://status.example.org:x", 5])
def test_a_status_url_that_cannot_be_read_is_refused(url):
    with pytest.raises(status_page.ConfigError, match="http:// or https:// address"):
        StatusBounds(url=url)


@pytest.mark.parametrize("url", ["", "   ", "https://status.example.org",
                                 "http://status.example.org:8080/page/"])
def test_an_empty_or_http_status_url_is_kept(url):
    assert StatusBounds(url=url).url == url


@pytest.fixture(autouse=True)
def _serve(monkeypatch):
    status_page._CACHE.clear()
    monkeypatch.setattr(status_page, "fetch",
                        lambda url, timeout: SUMMARY if url.endswith("summary.json") else DOC)


def test_every_status_among_same_named_components_is_kept():
    got = status_page.parse_components(DOC)
    assert got["Authentication"]["states"] == ["OPERATIONAL", "PARTIALOUTAGE"]


def _named(*statuses):
    return {"components": [{"name": "Storage", "status": one} if one is not None
                           else {"name": "Storage"} for one in statuses]}


@pytest.mark.parametrize("statuses,states", [
    (("DEGRADEDPERFORMANCE", "NEW_STATE"), ["DEGRADEDPERFORMANCE", "NEW_STATE"]),
    (("NEW_STATE", "DEGRADEDPERFORMANCE"), ["NEW_STATE", "DEGRADEDPERFORMANCE"]),
    (("DEGRADEDPERFORMANCE", "UNDERMAINTENANCE"), ["DEGRADEDPERFORMANCE", "UNDERMAINTENANCE"]),
    (("UNDERMAINTENANCE", "DEGRADEDPERFORMANCE"), ["UNDERMAINTENANCE", "DEGRADEDPERFORMANCE"]),
    (("OPERATIONAL", ""), ["OPERATIONAL", ""]),
    (("", "OPERATIONAL"), ["", "OPERATIONAL"]),
    (("OPERATIONAL", None), ["OPERATIONAL", ""]),
    (("  ", "MAJOROUTAGE", "new_state", "NEW_STATE"), ["", "MAJOROUTAGE", "NEW_STATE"]),
], ids=["known-first", "unknown-first", "degraded-first", "maintenance-first", "blank-last",
        "blank-first", "no-status-key", "several"])
def test_every_component_of_a_name_keeps_its_state(statuses, states):
    assert status_page.parse_components(_named(*statuses))["Storage"]["states"] == states


def test_only_listed_components_are_kept():
    snap = status_page.snapshot("gpu", _bounds("Netscratch (Global Scratch)"))["status_page"]
    assert snap["components"] == {"Netscratch (Global Scratch)": ["MAJOROUTAGE"]}
    assert snap["missing"] == []


def test_an_unrelated_outage_is_never_read():
    bounds = _bounds("SLURM Scheduler - Cannon")
    snap = status_page.snapshot("gpu", bounds)["status_page"]
    assert "Virtual Infrastructure - Boston" not in snap["components"]
    refusals, _ = status_page.problems(snap, status_page.listed(bounds, "gpu"), 0, 0)
    assert refusals == []


def test_no_listed_components_fetches_nothing(monkeypatch):
    monkeypatch.setattr(status_page, "fetch", lambda *a: pytest.fail("fetched"))
    assert status_page.snapshot("gpu", StatusBounds()) == {}


def test_an_entry_is_scoped_to_its_partitions():
    bounds = _bounds({"name": "Kempner Cluster GPU", "partitions": ["kempner_h100"]},
                     "SLURM Scheduler - Cannon")
    assert [n for n, _ in status_page.listed(bounds, "kempner_h100")] == [
        "Kempner Cluster GPU", "SLURM Scheduler - Cannon"]
    assert [n for n, _ in status_page.listed(bounds, "other")] == ["SLURM Scheduler - Cannon"]


def test_a_listed_name_that_is_not_on_the_page_is_a_note():
    bounds = _bounds("Gone Service")
    snap = status_page.snapshot("gpu", bounds)["status_page"]
    refusals, notes = status_page.problems(snap, status_page.listed(bounds, "gpu"), 0, 0)
    assert refusals == [] and any("Gone Service" in n for n in notes)


def _judged(monkeypatch, doc, *names, required, end=0):
    monkeypatch.setattr(status_page, "fetch",
                        lambda url, timeout: {} if url.endswith("summary.json") else doc)
    bounds = _bounds(*names, required=required)
    snap = status_page.snapshot("gpu", bounds)["status_page"]
    return status_page.problems(snap, status_page.listed(bounds, "gpu"), end, 0, required)


@pytest.mark.parametrize("doc,said", [
    (DOC, "component Gone Service is not on the status page, so its state is unknown"),
    ({"components": [{"name": "Gone Service", "status": ""}]},
     "Gone Service is listed without a status, so its state is unknown"),
    ({"components": [{"name": "Gone Service", "status": "under_review"}]},
     "Gone Service is UNDER_REVIEW, a status sgpu does not know"),
], ids=["not-listed", "no-status", "unknown-status"])
@pytest.mark.parametrize("required", [False, True])
def test_a_component_of_unknown_state_refuses_only_when_required(monkeypatch, doc, said,
                                                                  required):
    refusals, notes = _judged(monkeypatch, doc, "Gone Service", required=required)
    assert (refusals, notes) == (([said], []) if required else ([], [said]))


def test_a_known_status_beside_an_unknown_one_still_refuses_on_its_own(monkeypatch):
    doc = {"components": [{"name": "Scratch", "status": "MAJOROUTAGE"}]}
    refusals, _ = _judged(monkeypatch, doc, "Scratch", "Gone Service", required=True)
    assert refusals == ["Scratch is MAJOROUTAGE",
                        "component Gone Service is not on the status page, so its state is "
                        "unknown"]


@pytest.mark.parametrize("required", [False, True])
def test_live_block_blocks_on_a_missing_component_only_when_required(required):
    got = status_page.live_block("gpu", _bounds("Gone Service", required=required))
    assert got == ("status page: component Gone Service is not on the status page, so its "
                   "state is unknown" if required else None)


NEW_STATE = "Storage is NEW_STATE, a status sgpu does not know"

NO_STATUS = "Storage is listed without a status, so its state is unknown"


@pytest.mark.parametrize("statuses,said", [
    (("DEGRADEDPERFORMANCE", "NEW_STATE"), NEW_STATE),
    (("NEW_STATE", "DEGRADEDPERFORMANCE"), NEW_STATE),
    (("OPERATIONAL", ""), NO_STATUS),
    (("", "OPERATIONAL"), NO_STATUS),
    ((None, "OPERATIONAL"), NO_STATUS),
    (("",), NO_STATUS),
], ids=["known-first", "unknown-first", "blank-last", "blank-first", "no-status-key",
        "only-blank"])
@pytest.mark.parametrize("required", [False, True])
def test_an_unknown_state_is_not_hidden_by_a_sibling_of_the_same_name(monkeypatch, statuses,
                                                                       said, required):
    refusals, notes = _judged(monkeypatch, _named(*statuses), "Storage", required=required)
    assert (said in refusals) is required and (said in notes) is not required


def test_an_outage_beside_an_unknown_state_refuses_even_when_not_required(monkeypatch):
    refusals, notes = _judged(monkeypatch, _named("NEW_STATE", "MAJOROUTAGE"), "Storage",
                              required=False)
    assert refusals == ["Storage is MAJOROUTAGE"] and notes == [NEW_STATE]


@pytest.mark.parametrize("statuses", [("DEGRADEDPERFORMANCE", "NEW_STATE"),
                                      ("NEW_STATE", "DEGRADEDPERFORMANCE")])
def test_the_kill_step_blocks_on_a_required_unknown_state_in_either_order(monkeypatch,
                                                                          statuses):
    monkeypatch.setattr(status_page, "fetch",
                        lambda url, timeout: {} if url.endswith("summary.json")
                        else _named(*statuses))
    got = status_page.live_block("gpu", _bounds("Storage", required=True))
    assert got == "status page: %s" % NEW_STATE


BOTH_ORDERS = pytest.mark.parametrize("statuses", [
    ("DEGRADEDPERFORMANCE", "UNDERMAINTENANCE"), ("UNDERMAINTENANCE", "DEGRADEDPERFORMANCE")],
    ids=["degraded-first", "maintenance-first"])


@BOTH_ORDERS
@pytest.mark.parametrize("required", [False, True])
def test_maintenance_is_not_hidden_by_a_degraded_sibling(monkeypatch, statuses, required):
    refusals, notes = _judged(monkeypatch, _named(*statuses), "Storage", required=required)
    assert refusals == ["Storage is UNDERMAINTENANCE"]
    assert notes == ["Storage is DEGRADEDPERFORMANCE"]


@BOTH_ORDERS
def test_the_kill_step_blocks_on_maintenance_in_either_order(monkeypatch, statuses):
    monkeypatch.setattr(status_page, "fetch",
                        lambda url, timeout: {} if url.endswith("summary.json")
                        else _named(*statuses))
    got = status_page.live_block("gpu", _bounds("Storage"))
    assert got == "status page: Storage is UNDERMAINTENANCE"


@BOTH_ORDERS
@pytest.mark.parametrize("refuse_on,refused", [
    (["DEGRADEDPERFORMANCE"], {"DEGRADEDPERFORMANCE"}),
    (["UNDERMAINTENANCE"], {"UNDERMAINTENANCE"}),
    (["DEGRADEDPERFORMANCE", "UNDERMAINTENANCE"], {"DEGRADEDPERFORMANCE", "UNDERMAINTENANCE"}),
    ([], set()),
], ids=["degraded-only", "maintenance-only", "both", "none"])
def test_every_state_is_judged_against_the_components_own_refusing_statuses(
        monkeypatch, statuses, refuse_on, refused):
    entry = {"name": "Storage", "refuse_on": refuse_on}
    refusals, notes = _judged(monkeypatch, _named(*statuses), entry, required=True)
    assert set(refusals) == {"Storage is %s" % state for state in refused}
    assert set(notes) == {"Storage is %s" % state for state in statuses} - set(refusals)


def test_every_refusing_state_of_a_name_is_named(monkeypatch):
    refusals, _ = _judged(monkeypatch, _named("UNDERMAINTENANCE", "MAJOROUTAGE"), "Storage",
                          required=False)
    assert refusals == ["Storage is UNDERMAINTENANCE", "Storage is MAJOROUTAGE"]


def test_a_single_status_from_an_older_snapshot_is_still_judged():
    entries = status_page.listed(_bounds("Storage"), "gpu")
    snap = {"components": {"Storage": "UNDERMAINTENANCE"}}
    assert status_page.problems(snap, entries, 0, 0) == (["Storage is UNDERMAINTENANCE"], [])


def test_outage_refuses_and_degraded_is_a_note():
    bounds = _bounds("Netscratch (Global Scratch)", "Kempner Cluster GPU")
    snap = status_page.snapshot("gpu", bounds)["status_page"]
    refusals, notes = status_page.problems(snap, status_page.listed(bounds, "gpu"), 0, 0)
    assert refusals == ["Netscratch (Global Scratch) is MAJOROUTAGE"]
    assert "Kempner Cluster GPU is DEGRADEDPERFORMANCE" in notes


def test_an_entry_can_choose_its_own_refusing_statuses():
    bounds = _bounds({"name": "Kempner Cluster GPU", "refuse_on": ["DEGRADEDPERFORMANCE"]})
    snap = status_page.snapshot("gpu", bounds)["status_page"]
    refusals, _ = status_page.problems(snap, status_page.listed(bounds, "gpu"), 0, 0)
    assert refusals == ["Kempner Cluster GPU is DEGRADEDPERFORMANCE"]


def test_maintenance_inside_the_window_or_its_lead_refuses():
    bounds = _bounds("Infiniband - Holyoke/MGHPCC")
    snap = status_page.snapshot("gpu", bounds)["status_page"]
    entries = status_page.listed(bounds, "gpu")
    during = _at("2026-11-02T15:00:00")
    assert status_page.problems(snap, entries, during, 0)[0]
    assert status_page.problems(snap, entries, _at("2026-11-02T19:00:00"), 3 * 3600)[0]
    assert not status_page.problems(snap, entries, _at("2026-11-02T23:00:00"), 3600)[0]
    assert not status_page.problems(snap, entries, _at("2026-11-02T13:00:00"), 0)[0]


def test_incidents_that_are_not_operational_are_notes():
    snap = status_page.snapshot("gpu", _bounds("Authentication"))["status_page"]
    assert snap["incidents"] == ["FASRC websites (PARTIALOUTAGE)"]


def test_an_unreadable_page_is_marked_not_ok(monkeypatch):
    monkeypatch.setattr(status_page, "fetch", lambda *a: None)
    assert status_page.snapshot("gpu", _bounds("Authentication"))["status_page"]["ok"] is False


@pytest.mark.parametrize("entry", [
    {"name": ""}, {"nam": "x"}, {"name": "x", "partition": ["a"]},
    {"name": "x", "refuse_on": ["BROKEN"]}, "x", {"name": 5}, {"name": "x", "refuse_on": {}},
    {"name": "x", "partitions": "gpu"}])
def test_a_bad_entry_is_a_config_error(entry):
    with pytest.raises(settings.ConfigError):
        StatusBounds(components=[entry])


def _loaded(tmp_path, monkeypatch, text):
    """The [health.status] bounds of the health gate configuration ``text``, as a sweep loads it."""
    path = tmp_path / "sweep-health-gate.toml"
    path.write_text('[health.status]\nurl = "https://status.example.org"\nrequired = true\n'
                    + text)
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(path))
    settings._CONFIG_CACHE.clear()
    return health_gate.bounds_for("gpu").status


@pytest.mark.parametrize("fields, said", [
    ('name = "Storage"\nrefuse_on = {}\n',
     "refuse_on must be a list of statuses, such as [\"MAJOROUTAGE\"], not {}"),
    ('name = "Storage"\nrefuse_on = { MAJOROUTAGE = true }\n',
     "refuse_on must be a list of statuses, such as [\"MAJOROUTAGE\"], not {'MAJOROUTAGE': True}"),
    ('name = "Storage"\nrefuse_on = "MAJOROUTAGE"\n',
     "refuse_on must be a list of statuses, such as [\"MAJOROUTAGE\"], not 'MAJOROUTAGE'"),
    ('name = "Storage"\nrefuse_on = ["MAJOROUTAGE", 4]\n',
     "refuse_on must list each status as a quoted string, not 4"),
    ('name = "Storage"\nrefuse_on = ["BROKEN"]\n', "refuse_on does not know BROKEN"),
    ('name = "Storage"\npartitions = ["other"]\nrefuse_on = {}\n',
     "refuse_on must be a list of statuses"),
    ('name = "Storage"\npartitions = "gpu"\n', "partitions must be a list"),
    ('name = "Storage"\npartitions = [1]\n',
     "partitions must list each entry as a quoted string, not 1"),
    ('name = "Storage"\npartitions = {}\n', "partitions must be a list"),
    ("name = 5\n", "needs a name, as a quoted string"),
    ('name = ["Storage"]\n', "needs a name, as a quoted string"),
    ('name = "Storage"\nrefuse = ["MAJOROUTAGE"]\n', "does not know refuse"),
], ids=["refuse-on-empty-table", "refuse-on-table", "refuse-on-string", "refuse-on-number",
        "refuse-on-unknown", "refuse-on-table-for-another-partition", "partitions-string",
        "partitions-number", "partitions-table", "name-number", "name-list", "unknown-key"])
def test_a_component_field_sgpu_cannot_use_is_refused_when_the_file_loads(tmp_path, monkeypatch,
                                                                         fields, said):
    with pytest.raises(settings.ConfigError) as raised:
        _loaded(tmp_path, monkeypatch, "[[health.status.components]]\n" + fields)
    assert str(raised.value).startswith("[health.status] components entry 1 "), raised.value
    assert said in str(raised.value)


def test_a_component_table_with_an_empty_refuse_on_list_refuses_on_no_status(tmp_path,
                                                                           monkeypatch):
    bounds = _loaded(tmp_path, monkeypatch, '[[health.status.components]]\n'
                                            'name = "Netscratch (Global Scratch)"\n'
                                            'refuse_on = []\n')
    assert status_page.listed(bounds, "gpu") == [("Netscratch (Global Scratch)", [])]
    assert status_page.live_block("gpu", bounds) is None


def test_a_component_table_loads_as_the_gate_reads_it(tmp_path, monkeypatch):
    bounds = _loaded(tmp_path, monkeypatch, '[[health.status.components]]\n'
                                            'name = " Netscratch (Global Scratch) "\n'
                                            'partitions = ["gpu"]\n'
                                            'refuse_on = ["majoroutage"]\n')
    assert status_page.listed(bounds, "gpu") == [("Netscratch (Global Scratch)", ["MAJOROUTAGE"])]
    assert status_page.listed(bounds, "other") == []
    assert status_page.live_block("gpu", bounds) == (
        "status page: Netscratch (Global Scratch) is MAJOROUTAGE")


def test_an_unknown_refuse_on_status_is_a_config_error():
    with pytest.raises(settings.ConfigError):
        status_page.listed(StatusBounds(refuse_on=["NOPE"], components=[{"name": "x"}]), "gpu")


def test_live_block_names_the_component():
    got = status_page.live_block("gpu", _bounds("Netscratch (Global Scratch)"))
    assert got == "status page: Netscratch (Global Scratch) is MAJOROUTAGE"


def test_live_block_is_quiet_when_nothing_listed_is_down():
    assert status_page.live_block("gpu", _bounds("SLURM Scheduler - Cannon")) is None


def test_live_block_on_an_unreadable_page_blocks_only_when_required(monkeypatch):
    monkeypatch.setattr(status_page, "fetch", lambda *a: None)
    assert status_page.live_block("gpu", _bounds("Authentication")) is None
    status_page._CACHE.clear()
    assert status_page.live_block("gpu", _bounds("Authentication", required=True))


@pytest.mark.usefixtures("cancels_jobs")
def test_the_kill_step_blocks_on_a_listed_outage(monkeypatch, tmp_path):
    from sgpu.sweep import health_gate
    monkeypatch.setattr(health_gate, "bounds_for",
                        lambda partition, table=None: health_gate.HealthBounds(
                            status=_bounds("Netscratch (Global Scratch)")))
    seen = {}
    monkeypatch.setattr(kill_jobs, "decide",
                        lambda records, **kw: seen.update(kw) or [])
    kill_jobs.decide_records([{"partition": "gpu", "run_id": "R"}],
                             judged_health(run_id="R", status_page={
                                 "ok": True,
                                 "components": {"Netscratch (Global Scratch)": "OPERATIONAL"}}),
                             str(tmp_path), execute=True, stale_ok=True,
                             verdict=round_record(run_id="R"))
    assert "Netscratch" in seen["blocked"]


class _Answer:
    """A response whose reads give body in chunks, or raise it when body is an exception."""

    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read1(self, size):
        if isinstance(self.body, Exception):
            raise self.body
        part, self.body = self.body[:size], self.body[size:]
        return part


def _answered(monkeypatch, failure=None, body=b"{}"):
    """Point the real fetch at a urlopen that raises failure or answers body; the URLs asked come back."""
    asked = []

    def urlopen(request, timeout):
        asked.append(request.full_url)
        if failure is not None:
            raise failure
        return _Answer(body)

    monkeypatch.setattr(status_page, "fetch", FETCH)
    monkeypatch.setattr(status_page.urllib.request, "urlopen", urlopen)
    return asked


BROKEN = {
    "incomplete-read": {"body": http.client.IncompleteRead(b'{"components": [', 4096)},
    "remote-disconnected": {"failure": http.client.RemoteDisconnected(
        "Remote end closed connection without response")},
    "bad-status-line": {"failure": http.client.BadStatusLine("HTTP/1.1 garbage")},
}
UNREADABLE = {
    **BROKEN,
    "line-too-long": {"failure": http.client.LineTooLong("header line")},
    "connection-refused": {"failure": ConnectionRefusedError(111, "Connection refused")},
    "not-json": {"body": b"<html>down for maintenance</html>"},
    "not-utf-8": {"body": b"\xff\xfe"},
    "not-an-object": {"body": b'["components"]'},
    "nested-too-deep": {"body": b"[" * 100000 + b"]" * 100000},
}


@pytest.mark.parametrize("answer", list(UNREADABLE.values()), ids=list(UNREADABLE))
def test_a_page_that_cannot_be_read_gives_no_document(monkeypatch, answer):
    asked = _answered(monkeypatch, **answer)
    assert status_page.fetch(URL, 1) is None
    assert asked == [URL]


def test_a_page_that_answers_gives_its_document(monkeypatch):
    _answered(monkeypatch, body=b'{"components": []}')
    assert status_page.fetch(URL, 1) == {"components": []}


@pytest.mark.parametrize("answer", list(BROKEN.values()), ids=list(BROKEN))
@pytest.mark.parametrize("required", [False, True])
def test_a_broken_answer_is_an_unreadable_page_that_blocks_the_kill_step_only_when_required(
        monkeypatch, answer, required):
    asked = _answered(monkeypatch, **answer)
    bounds = _bounds("Authentication", required=required)
    assert status_page.snapshot("gpu", bounds)["status_page"]["ok"] is False
    assert status_page.live_block("gpu", bounds) == (
        "status page could not be read" if required else None)
    assert asked == [URL]


START = "2026-11-02T14:00:00Z"
UNREADABLE_PAGES = {
    "components-not-a-list": {"components": "abc"},
    "component-not-an-object": {"components": ["x"]},
    "components-null": {"components": None},
    "no-components": {"error": "rate limited"},
    "name-not-text": {"components": [{"name": 5, "status": "OPERATIONAL"}]},
}
UNUSABLE_ENTRIES = {
    "status-not-text": {"status": 3},
    "maintenance-not-a-list": {"activeMaintenances": "none"},
    "maintenance-not-an-object": {"activeMaintenances": ["x"]},
    "maintenance-without-start": {"activeMaintenances": [{"name": "Monthly"}]},
    "start-not-a-time": {"activeMaintenances": [{"start": "soon"}]},
    "end-not-a-time": {"activeMaintenances": [{"start": START, "end": "later"}]},
    "duration-soon": {"activeMaintenances": [{"start": START, "duration": "soon"}]},
    "duration-not-a-number": {"activeMaintenances": [{"start": START, "duration": [30]}]},
    "duration-negative": {"activeMaintenances": [{"start": START, "duration": -30}]},
    "maintenance-name-not-text": {"activeMaintenances": [{"start": START, "name": 7}]},
    "start-without-zone": {"activeMaintenances": [{"start": "2026-11-02T14:00:00"}]},
    "start-offset-without-colon": {"activeMaintenances": [{"start": "2026-11-02T14:00:00-0500"}]},
    "start-offset-in-hours": {"activeMaintenances": [{"start": "2026-11-02T14:00:00+05"}]},
    "start-zone-name": {"activeMaintenances": [{"start": "2026-11-02T14:00:00 EST"}]},
    "start-offset-out-of-range": {"activeMaintenances": [{"start": "2026-11-02T14:00:00+24:00"}]},
    "start-empty-fraction": {"activeMaintenances": [{"start": "2026-11-02T14:00:00.Z"}]},
    "start-space-for-t": {"activeMaintenances": [{"start": "2026-11-02 14:00:00Z"}]},
    "start-no-such-day": {"activeMaintenances": [{"start": "2026-02-30T14:00:00Z"}]},
    "end-with-trailing-text": {"activeMaintenances": [{"start": START,
                                                       "end": "2026-11-02T18:00:00Zjunk"}]},
}
UNREADABLE_SUMMARIES = {
    "not-fetched": None,
    "incidents-not-a-list": {"activeIncidents": "none"},
    "incident-not-an-object": {"activeIncidents": ["x"]},
    "impact-not-text": {"activeIncidents": [{"name": "Outage", "impact": 3}]},
    "incident-name-not-text": {"activeIncidents": [{"name": ["Outage"], "impact": "MAJOROUTAGE"}]},
}
CANNOT_USE = ("component Storage has an entry on the status page that sgpu cannot use, so its "
              "state is unknown")


def _storage(**fields):
    return dict({"name": "Storage", "status": "OPERATIONAL"}, **fields)


@pytest.mark.parametrize("doc", list(UNREADABLE_PAGES.values()), ids=list(UNREADABLE_PAGES))
@pytest.mark.parametrize("required", [False, True])
def test_a_page_whose_components_cannot_be_told_apart_is_unreadable(monkeypatch, doc, required):
    monkeypatch.setattr(status_page, "fetch",
                        lambda url, timeout: {} if url.endswith("summary.json") else doc)
    bounds = _bounds("Storage", required=required)
    assert status_page.snapshot("gpu", bounds)["status_page"]["ok"] is False
    assert status_page.live_block("gpu", bounds) == (
        "status page could not be read" if required else None)


@pytest.mark.parametrize("fields", list(UNUSABLE_ENTRIES.values()), ids=list(UNUSABLE_ENTRIES))
@pytest.mark.parametrize("required", [False, True])
def test_a_listed_component_whose_entry_cannot_be_used_has_an_unknown_state(monkeypatch, fields,
                                                                            required):
    refusals, notes = _judged(monkeypatch, {"components": [_storage(**fields)]}, "Storage",
                              required=required)
    assert (refusals, notes) == (([CANNOT_USE], []) if required else ([], [CANNOT_USE]))


def test_an_entry_that_cannot_be_used_is_kept_as_unreadable_with_what_it_can_use():
    got = status_page.parse_components({"components": [_storage(**UNUSABLE_ENTRIES["duration-soon"])]})
    assert got == {"Storage": {"states": ["OPERATIONAL"],
                               "maintenance": [{"name": "", "start": _at(START), "end": None}],
                               "readable": False}}


ACTIVE = {"name": "Monthly", "start": "2020-01-01T00:00:00Z", "end": "2099-01-01T00:00:00Z"}


def test_an_entry_keeps_each_part_it_can_use_beside_the_parts_it_cannot():
    doc = {"components": [_storage(status="MAJOROUTAGE", activeMaintenances=[
        "x", {"name": "Lost"}, ACTIVE, dict(ACTIVE, name="Late", end="later"),
        dict(ACTIVE, name=7)])]}
    start, end = _at(ACTIVE["start"]), _at(ACTIVE["end"])
    assert status_page.parse_components(doc) == {"Storage": {
        "states": ["MAJOROUTAGE"],
        "maintenance": [{"name": "Monthly", "start": start, "end": end},
                        {"name": "Late", "start": start, "end": None},
                        {"name": "", "start": start, "end": end}],
        "readable": False}}


MIXED = {
    "outage-beside-maintenance-not-a-list": (
        _storage(status="MAJOROUTAGE", activeMaintenances="none"), "Storage is MAJOROUTAGE"),
    "outage-beside-maintenance-not-an-object": (
        _storage(status="MAJOROUTAGE", activeMaintenances=["x"]), "Storage is MAJOROUTAGE"),
    "outage-beside-maintenance-without-start": (
        _storage(status="MAJOROUTAGE", activeMaintenances=[{"name": "Monthly"}]),
        "Storage is MAJOROUTAGE"),
    "maintenance-beside-status-not-text": (
        _storage(status=3, activeMaintenances=[ACTIVE]), "Storage has maintenance Monthly"),
    "maintenance-beside-one-not-an-object": (
        _storage(activeMaintenances=["x", ACTIVE]), "Storage has maintenance Monthly"),
    "maintenance-beside-one-without-start": (
        _storage(activeMaintenances=[{"name": "Lost"}, ACTIVE]), "Storage has maintenance Monthly"),
    "maintenance-with-end-not-a-time": (
        _storage(activeMaintenances=[dict(ACTIVE, end="later")]), "Storage has maintenance Monthly"),
    "maintenance-with-duration-soon": (
        _storage(activeMaintenances=[{"name": "Monthly", "start": ACTIVE["start"],
                                      "duration": "soon"}]),
        "Storage has maintenance Monthly"),
    "maintenance-with-name-not-text": (
        _storage(activeMaintenances=[dict(ACTIVE, name=7)]), "Storage has maintenance scheduled"),
}


@pytest.mark.parametrize("component,said", list(MIXED.values()), ids=list(MIXED))
@pytest.mark.parametrize("required", [False, True])
def test_what_an_entry_can_use_refuses_beside_what_it_cannot(monkeypatch, component, said,
                                                            required):
    refusals, notes = _judged(monkeypatch, {"components": [component]}, "Storage",
                              required=required, end=int(time.time()))
    assert refusals == ([CANNOT_USE, said] if required else [said])
    assert notes == ([] if required else [CANNOT_USE])


@pytest.mark.parametrize("component,said", list(MIXED.values()), ids=list(MIXED))
@pytest.mark.parametrize("required", [False, True])
def test_the_kill_step_blocks_on_what_an_entry_can_use_beside_what_it_cannot(monkeypatch,
                                                                            component, said,
                                                                            required):
    monkeypatch.setattr(status_page, "fetch",
                        lambda url, timeout: {} if url.endswith("summary.json")
                        else {"components": [component]})
    got = status_page.live_block("gpu", _bounds("Storage", required=required))
    assert got == "status page: %s" % "; ".join([CANNOT_USE, said] if required else [said])


def test_an_outage_beside_an_entry_that_cannot_be_used_still_refuses(monkeypatch):
    doc = {"components": [_storage(status="MAJOROUTAGE"),
                          _storage(**UNUSABLE_ENTRIES["duration-soon"])]}
    refusals, notes = _judged(monkeypatch, doc, "Storage", required=False)
    assert (refusals, notes) == (["Storage is MAJOROUTAGE"], [CANNOT_USE])


def test_an_entry_that_cannot_be_used_on_an_unlisted_component_changes_nothing(monkeypatch):
    doc = {"components": [_storage(status="MAJOROUTAGE"),
                          dict(UNUSABLE_ENTRIES["duration-soon"], name="Elsewhere")]}
    assert _judged(monkeypatch, doc, "Storage", required=True) == (["Storage is MAJOROUTAGE"], [])


@pytest.mark.parametrize("duration,minutes", [(90, 90), ("90", 90), (90.0, 90), (None, None),
                                              ("", None), (0, None)])
def test_a_maintenance_duration_sets_its_end(duration, minutes):
    doc = {"components": [_storage(activeMaintenances=[{"start": START, "duration": duration}])]}
    window = status_page.parse_components(doc)["Storage"]["maintenance"][0]
    assert window["end"] == (None if minutes is None else _at(START) + minutes * 60)


@pytest.mark.parametrize("start, end", [
    ("2026-11-08T17:00:00Z", "2026-11-08T18:00:00Z"),
    ("2026-11-08T17:00:00+00:00", "2026-11-08T18:00:00-00:00"),
    ("2026-11-08T12:00:00-05:00", "2026-11-08T13:00:00.000-05:00"),
    ("2026-11-08T22:30:00.5+05:30", "2026-11-08T23:30:00.123456789+05:30"),
], ids=["utc", "zero-offsets", "minus-0500", "plus-0530"])
def test_a_maintenance_time_is_read_in_its_own_zone(start, end):
    doc = {"components": [_storage(activeMaintenances=[{"name": "Monthly", "start": start,
                                                        "end": end}])]}
    assert status_page.parse_components(doc)["Storage"] == {
        "states": ["OPERATIONAL"], "readable": True,
        "maintenance": [{"name": "Monthly", "start": _at("2026-11-08T17:00:00"),
                         "end": _at("2026-11-08T18:00:00")}]}


def _stamp(epoch, minutes, fraction=""):
    """``epoch`` as a status page may give it: the wall time ``minutes`` east of UTC."""
    wall = datetime.datetime.fromtimestamp(
        epoch, datetime.timezone(datetime.timedelta(minutes=minutes)))
    zone = wall.strftime("%z")
    return wall.strftime("%Y-%m-%dT%H:%M:%S") + fraction + (
        zone[:3] + ":" + zone[3:] if minutes else "Z")


def _maintained(monkeypatch, start, end):
    window = {"name": "Monthly", "start": start, "end": end}
    monkeypatch.setattr(status_page, "fetch",
                        lambda url, timeout: {} if url.endswith("summary.json")
                        else {"components": [_storage(activeMaintenances=[window])]})
    return status_page.live_block("gpu", _bounds("Storage"))


@pytest.mark.parametrize("minutes", [0, -5 * 60, 5 * 60 + 30],
                         ids=["utc", "minus-0500", "plus-0530"])
@pytest.mark.parametrize("fraction", ["", ".000", ".123456789"],
                         ids=["whole", "millis", "nanos"])
def test_the_kill_step_blocks_on_maintenance_under_way_in_any_zone(monkeypatch, minutes,
                                                                    fraction):
    now = int(time.time())
    got = _maintained(monkeypatch, _stamp(now - 1800, minutes, fraction),
                      _stamp(now + 1800, minutes, fraction))
    assert got == "status page: Storage has maintenance Monthly"


@pytest.mark.parametrize("minutes", [-5 * 60, 5 * 60 + 30], ids=["minus-0500", "plus-0530"])
def test_the_kill_step_passes_maintenance_whose_wall_time_alone_covers_now(monkeypatch, minutes):
    now, shift = int(time.time()), minutes * 60
    got = _maintained(monkeypatch, _stamp(now - shift - 1800, minutes),
                      _stamp(now - shift + 1800, minutes))
    assert got is None


@pytest.mark.parametrize("summary", list(UNREADABLE_SUMMARIES.values()),
                         ids=list(UNREADABLE_SUMMARIES))
@pytest.mark.parametrize("required", [False, True])
def test_incidents_that_cannot_be_read_count_like_an_unknown_state(monkeypatch, summary, required):
    monkeypatch.setattr(status_page, "fetch",
                        lambda url, timeout: summary if url.endswith("summary.json") else DOC)
    bounds = _bounds("SLURM Scheduler - Cannon", required=required)
    snap = status_page.snapshot("gpu", bounds)["status_page"]
    assert snap["ok"] is True and snap["incidents"] is None
    said = "the incidents on the status page could not be read"
    refusals, notes = status_page.problems(snap, status_page.listed(bounds, "gpu"), 0, 0, required)
    assert (refusals, notes) == (([said], []) if required else ([], [said]))


def test_a_summary_without_incidents_has_none(monkeypatch):
    monkeypatch.setattr(status_page, "fetch",
                        lambda url, timeout: {"page": {}} if url.endswith("summary.json") else DOC)
    bounds = _bounds("SLURM Scheduler - Cannon", required=True)
    assert status_page.snapshot("gpu", bounds)["status_page"]["incidents"] == []


class _Trickle:
    """A response that gives one byte of its body each pause seconds."""

    def __init__(self, body, pause):
        self.body = body
        self.pause = pause
        self.reads = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read1(self, size):
        self.reads += 1
        time.sleep(self.pause)
        part, self.body = self.body[:1], self.body[1:]
        return part


def _trickling(monkeypatch, body, pause):
    trickle = _Trickle(body, pause)
    monkeypatch.setattr(status_page, "fetch", FETCH)
    monkeypatch.setattr(status_page.urllib.request, "urlopen", lambda request, timeout: trickle)
    return trickle


@pytest.mark.parametrize("required", [False, True])
def test_a_body_that_trickles_past_the_deadline_is_unreadable(monkeypatch, required):
    trickle = _trickling(monkeypatch, b'{"components": []}' + b" " * 200, 0.02)
    bounds = _bounds("Storage", timeout_s=0.3, required=required)
    started = time.monotonic()
    assert status_page.live_block("gpu", bounds) == (
        "status page could not be read" if required else None)
    assert time.monotonic() - started < 1.0
    assert status_page.snapshot("gpu", bounds)["status_page"]["ok"] is False
    time.sleep(0.2)
    reads = trickle.reads
    time.sleep(0.2)
    assert trickle.reads == reads and trickle.body, "the read went on after its deadline"


def test_a_body_that_trickles_in_before_the_deadline_is_read(monkeypatch):
    _trickling(monkeypatch, b'{"components": []}', 0.01)
    assert status_page.fetch(URL, 5) == {"components": []}


def test_an_answer_that_never_starts_is_unreadable_at_the_deadline(monkeypatch):
    release = threading.Event()

    def urlopen(request, timeout):
        release.wait(5)
        raise ConnectionResetError("released")

    monkeypatch.setattr(status_page, "fetch", FETCH)
    monkeypatch.setattr(status_page.urllib.request, "urlopen", urlopen)
    started = time.monotonic()
    try:
        assert status_page.fetch(URL, 0.3) is None
        assert time.monotonic() - started < 1.0
    finally:
        release.set()
