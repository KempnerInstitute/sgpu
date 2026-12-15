import dataclasses
import datetime
import http.client
import json
import re
import threading
import time
import urllib.request

from sgpu import _cliutil

from . import records, settings
from .settings import ConfigError

RANK = {"OPERATIONAL": 0, "UNDERMAINTENANCE": 1, "DEGRADEDPERFORMANCE": 1,
        "MINOROUTAGE": 2, "PARTIALOUTAGE": 3, "MAJOROUTAGE": 4}

REFUSE_ON = ("PARTIALOUTAGE", "MINOROUTAGE", "MAJOROUTAGE", "UNDERMAINTENANCE")

ENTRY_KEYS = frozenset(("name", "partitions", "refuse_on"))

CACHE_SECONDS = 120

CHUNK = 65536


@dataclasses.dataclass
class StatusBounds:
    url: str = ""
    timeout_s: float = 10.0
    refuse_on: list[str] = dataclasses.field(default_factory=lambda: list(REFUSE_ON))
    required: bool = False
    components: list[dict] = dataclasses.field(default_factory=list)

    def __post_init__(self) -> None:
        """Refuse any field sgpu cannot use, those of each component included."""
        settings.bounded("timeout_s", self.timeout_s, "a number of seconds above 0", 0,
                         above=True)
        settings.switch("required", self.required)
        _check_url(self.url)
        _levels(self.refuse_on, "refuse_on")
        _components(self.components)


def _check_url(url) -> None:
    """Refuse a page address sgpu cannot read; the message does not repeat the address."""
    if isinstance(url, str) and not url.strip():
        return
    if "@" in str(url):
        raise ConfigError("url must not carry a credential: sgpu reads the status page "
                          "without one, so the page has to be public")
    if not isinstance(url, str) or not _cliutil.is_http_url(url):
        raise ConfigError("url must be an http:// or https:// address with a host")


def _levels(values, where: str) -> list[str]:
    """A list of statuses, each a quoted string sgpu knows, in upper case. Empty is allowed."""
    if not isinstance(values, (list, tuple)):
        raise ConfigError("%s must be a list of statuses, such as [\"MAJOROUTAGE\"], not %s"
                          % (where, _cliutil.shown(values)))
    strange = [v for v in values if not isinstance(v, str)]
    if strange:
        raise ConfigError("%s must list each status as a quoted string, not %s"
                          % (where, _cliutil.shown(strange[0])))
    levels = [v.strip().upper() for v in values]
    unknown = sorted(set(levels) - set(RANK))
    if unknown:
        raise ConfigError("%s does not know %s. Valid: %s"
                          % (where, ", ".join(_cliutil.redact_value(k) for k in unknown),
                             ", ".join(RANK)))
    return levels


def _component(entry, where: str) -> dict:
    """One ``[[health.status.components]]`` table with every field checked: a ``name``, the
    ``partitions`` it applies to (empty for all) and, when given, its own ``refuse_on``."""
    if not isinstance(entry, dict):
        raise ConfigError("%s must be a table" % where)
    unknown = sorted(set(entry) - ENTRY_KEYS)
    if unknown:
        raise ConfigError("%s does not know %s. Valid keys: %s"
                          % (where, ", ".join(_cliutil.redact_value(k) for k in unknown),
                             ", ".join(sorted(ENTRY_KEYS))))
    name = entry.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ConfigError("%s needs a name, as a quoted string" % where)
    try:
        partitions = settings.names("partitions", entry.get("partitions"))
    except ConfigError as exc:
        raise ConfigError("%s %s" % (where, exc)) from exc
    checked = {"name": name.strip(), "partitions": partitions}
    if "refuse_on" in entry:
        checked["refuse_on"] = _levels(entry["refuse_on"], where + " refuse_on")
    return checked


def _components(components) -> list[dict]:
    """Every ``[[health.status.components]]`` table, each checked by :func:`_component`."""
    if not isinstance(components, list):
        raise ConfigError("components must be a list of [[health.status.components]] tables, "
                          "not %s" % _cliutil.shown(components))
    return [_component(entry, "components entry %d" % index)
            for index, entry in enumerate(components, 1)]


def listed(bounds: StatusBounds, partition: str) -> list[tuple[str, list[str]]]:
    """(component name, statuses that refuse) for the entries that apply to this partition."""
    if bounds.components and not str(bounds.url).strip():
        raise ConfigError("[health.status] lists components but no url to read them from")
    default = _levels(bounds.refuse_on, "[health.status] refuse_on")
    return [(entry["name"], entry.get("refuse_on", default))
            for entry in _components(bounds.components)
            if not entry["partitions"] or partition in entry["partitions"]]


def fetch(url: str, timeout: float) -> dict | None:
    """The page's JSON object, or None when it cannot be read whole within timeout seconds.

    The socket timeout bounds each socket operation only, and not the address lookup, so the
    read runs in a thread that the caller stops waiting for at the deadline. The thread itself
    gives up at the first chunk of the body after the deadline.
    """
    deadline = time.monotonic() + timeout
    answer: list[dict | None] = []
    reader = threading.Thread(target=lambda: answer.append(_fetched(url, timeout, deadline)),
                              daemon=True)
    reader.start()
    reader.join(max(0.0, deadline - time.monotonic()))
    return answer[0] if answer else None


def _fetched(url: str, timeout: float, deadline: float) -> dict | None:
    """The page's JSON object, or None when it cannot be fetched, spoken to over HTTP or decoded."""
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "sgpu-sweep"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = _body(response, deadline)
        doc = None if body is None else json.loads(body.decode("utf-8"))
    except (OSError, ValueError, RecursionError, http.client.HTTPException):
        return None
    return doc if isinstance(doc, dict) else None


def _body(response, deadline: float) -> bytes | None:
    """The whole body, or None when it is still arriving at the deadline."""
    parts = []
    while time.monotonic() < deadline:
        part = response.read1(CHUNK)
        if not part:
            return b"".join(parts)
        parts.append(part)
    return None


class UnreadablePage(Exception):
    """An answer from the status page whose shape sgpu cannot use."""


def _objects(holder: dict, key: str, needed: bool = False) -> list[dict]:
    """holder[key] as a list of JSON objects; absent or null is an empty list unless needed."""
    value = holder.get(key)
    if value is None and not needed:
        return []
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise UnreadablePage("%s is not a list of objects" % key)
    return value


def _text(holder: dict, key: str) -> str:
    """holder[key] stripped; absent or null is empty, and a value that is not text is unusable."""
    value = holder.get(key)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise UnreadablePage("%s is not text" % key)
    return value.strip()


_TIME = re.compile(r"([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2})(?:\.[0-9]+)?"
                   r"(Z|[+-][0-9]{2}:[0-9]{2})")


def _epoch(text: str) -> int | None:
    """Epoch seconds of a time such as ``2026-11-08T12:00:00.000-05:00``, or None.

    The time must name its zone, ``Z`` or an offset ``+HH:MM`` or ``-HH:MM``, and is read in
    it; fractional seconds are allowed and dropped. Any other form is None, a time without a
    zone included, since the zone it means is not known.
    """
    found = _TIME.fullmatch(text)
    if found is None:
        return None
    try:
        moment = datetime.datetime.strptime("".join(found.groups()), "%Y-%m-%dT%H:%M:%S%z")
    except ValueError:
        return None
    return int(moment.timestamp())


def _moment(item: dict, key: str) -> int | None:
    """item[key] in epoch seconds; absent or empty is None, and text that is no time is unusable."""
    text = _text(item, key)
    if not text:
        return None
    moment = _epoch(text)
    if moment is None:
        raise UnreadablePage("%s is not a time" % key)
    return moment


def _minutes(value) -> int:
    """A maintenance duration in whole minutes; absent or empty is 0, meaning no end is known."""
    if value is None or value == "":
        return 0
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise UnreadablePage("duration is not a number of minutes")
    try:
        minutes = int(value)
    except (ValueError, OverflowError) as exc:
        raise UnreadablePage("duration is not a number of minutes") from exc
    if minutes < 0:
        raise UnreadablePage("duration is negative")
    return minutes


def _window_of(item: object) -> tuple[dict, bool]:
    """An active maintenance, and whether every field of it could be read.

    An end of None means the page gives none. An end or duration that cannot be read is
    unknown, so the end is None too, and a name that cannot be read is empty. A maintenance
    without a start that can be read cannot be placed in time and raises UnreadablePage.
    """
    if not isinstance(item, dict):
        raise UnreadablePage("a maintenance is not an object")
    start = _moment(item, "start")
    if start is None:
        raise UnreadablePage("a maintenance has no start")
    whole = True
    try:
        name = _text(item, "name")
    except UnreadablePage:
        name, whole = "", False
    try:
        end = _moment(item, "end")
        minutes = _minutes(item.get("duration")) if end is None else 0
    except UnreadablePage:
        end, minutes, whole = None, 0, False
    if minutes:
        end = start + minutes * 60
    return {"name": name, "start": start, "end": end}, whole


def _windows(component: dict) -> tuple[list[dict], bool]:
    """The active maintenances that can be placed in time, and whether all of them could be read."""
    value = component.get("activeMaintenances")
    if value is None:
        return [], True
    if not isinstance(value, list):
        return [], False
    windows, whole = [], True
    for item in value:
        try:
            window, complete = _window_of(item)
        except UnreadablePage:
            whole = False
            continue
        windows.append(window)
        whole = whole and complete
    return windows, whole


def parse_components(doc: dict | None) -> dict[str, dict]:
    """name -> {"states", "maintenance", "readable"} over every component of that name.

    ``states`` holds each status reported under the name, once and in page order, a missing or
    blank one as "". Every one of them is judged, so no status is ranked away by another. A
    component whose status or maintenance cannot all be used is kept with ``readable`` false,
    and with the status and each maintenance that can be used, so a field that cannot be read
    never hides one that can. An answer that has no list of components, each an object with a
    text name, raises UnreadablePage, as does no answer.
    """
    if not isinstance(doc, dict):
        raise UnreadablePage("the answer is not a JSON object")
    out: dict[str, dict] = {}
    for component in _objects(doc, "components", needed=True):
        name = _text(component, "name")
        if not name:
            continue
        have = out.setdefault(name, {"states": [], "maintenance": [], "readable": True})
        try:
            status = _text(component, "status").upper()
        except UnreadablePage:
            have["readable"] = False
        else:
            if status not in have["states"]:
                have["states"].append(status)
        windows, whole = _windows(component)
        if not whole:
            have["readable"] = False
        for window in windows:
            if window not in have["maintenance"]:
                have["maintenance"].append(window)
    return out


def _incidents(doc: dict | None) -> list[str] | None:
    """The active incidents to note, or None when the summary could not be fetched or used."""
    if not isinstance(doc, dict):
        return None
    try:
        return ["%s (%s)" % (_text(i, "name") or "?", _text(i, "impact") or "?")
                for i in _objects(doc, "activeIncidents")
                if _text(i, "impact").upper() != "OPERATIONAL"]
    except UnreadablePage:
        return None


_CACHE: dict[tuple, tuple[float, dict]] = {}


def snapshot(partition: str, bounds: StatusBounds) -> dict:
    """Only the listed components are kept. Empty when none apply: nothing is fetched."""
    names = listed(bounds, partition)
    if not names:
        return {}
    key = (bounds.url, tuple(sorted(n for n, _ in names)))
    cached = _CACHE.get(key)
    if cached and time.monotonic() - cached[0] < CACHE_SECONDS:
        return cached[1]
    base = bounds.url.rstrip("/")
    try:
        found = parse_components(fetch(base + "/v2/components.json", bounds.timeout_s))
    except UnreadablePage:
        found = None
    if found is None:
        result = {"status_page": {"ok": False, "fetched_at": records.utcnow()}}
    else:
        wanted = [n for n, _ in names]
        result = {"status_page": {
            "ok": True,
            "fetched_at": records.utcnow(),
            "components": {n: found[n]["states"] for n in wanted if n in found},
            "maintenance": {n: found[n]["maintenance"] for n in wanted
                            if n in found and found[n]["maintenance"]},
            "missing": [n for n in wanted if n not in found],
            "unreadable": [n for n in wanted if n in found and not found[n]["readable"]],
            "incidents": _incidents(fetch(base + "/summary.json", bounds.timeout_s)),
        }}
    _CACHE[key] = (time.monotonic(), result)
    return result


def problems(status: dict, entries: list[tuple[str, list[str]]], end: int,
             lead_s: int, required: bool = False) -> tuple[list[str], list[str]]:
    """(refusals, notes). Maintenance counts if it began by end and ended after end - lead_s.

    Every status reported under a listed component's name is judged, and any of them that is
    among that component's refusing statuses refuses. A component the page does not show, or
    shows without a status, in a status sgpu does not know or in an entry it cannot use, has
    an unknown state: a refusal when the page is required, and a note otherwise. Incidents
    that could not be read count the same way.
    """
    refusals: list[str] = []
    notes: list[str] = []
    components = status.get("components") or {}
    missing = set(status.get("missing") or [])
    unreadable = set(status.get("unreadable") or [])
    unknown = refusals if required else notes
    for name, levels in entries:
        if name in unreadable:
            unknown.append("component %s has an entry on the status page that sgpu cannot use, "
                           "so its state is unknown" % name)
        states = components.get(name)
        if states is None:
            where = "is not on the status page" if name in missing else "was not read"
            unknown.append("component %s %s, so its state is unknown" % (name, where))
            continue
        for state in [states] if isinstance(states, str) else states:
            if state not in RANK:
                unknown.append("%s is %s, a status sgpu does not know" % (name, state) if state
                               else "%s is listed without a status, so its state is unknown"
                               % name)
            elif state in levels:
                refusals.append("%s is %s" % (name, state))
            elif RANK[state] > 0:
                notes.append("%s is %s" % (name, state))
        for window in (status.get("maintenance") or {}).get(name, []):
            if window["start"] <= end and (window["end"] is None or window["end"] >= end - lead_s):
                refusals.append("%s has maintenance %s" % (name, window.get("name") or "scheduled"))
    incidents = status.get("incidents", [])
    if incidents is None:
        unknown.append("the incidents on the status page could not be read")
    notes.extend("incident: %s" % i for i in incidents or [])
    return refusals, notes


def live_block(partition: str, bounds: StatusBounds) -> str | None:
    """One fetch for the kill step. A page that cannot be read blocks only when [health.status] required."""
    names = listed(bounds, partition)
    if not names:
        return None
    status = snapshot(partition, bounds).get("status_page", {})
    if not status.get("ok"):
        return "status page could not be read" if bounds.required else None
    refusals, _ = problems(status, names, int(time.time()), 0, bounds.required)
    if not refusals:
        return None
    return "status page: %s" % "; ".join(refusals)
