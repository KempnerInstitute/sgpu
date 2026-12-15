import dataclasses
import json
import math
import os
import sqlite3
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from typing import NamedTuple

from sgpu import _cliutil, _epoch

from . import records, settings, status_page
from .vocabulary import CPU_WASTEFUL, GPU_WASTEFUL, QUALIFIER, WASTEFUL

SHARES = ("min_series_ratio", "max_zero_power_share", "min_coverage", "max_confirmed_share",
          "max_disrupted_share", "max_unhealthy_nodes_share", "max_silent_nodes_share")

SECONDS = ("max_slurm_latency_s", "max_sched_cycle_s", "storage_timeout_s")

SWITCHES = ("refuse_on_maint_reservation", "storage_scan_procs", "storage_refuse_on_warn")

HISTORY_RUNS = 20

PASS = "pass"
REFUSED = "refused"
NOTE = "note"
UNCHECKED = "unchecked"

CLUSTER = "cluster"
PARTITION = "partition"

OUTCOMES = (PASS, REFUSED, NOTE, UNCHECKED)

SCOPES = (CLUSTER, PARTITION)


@dataclasses.dataclass
class HealthBounds:
    min_series_ratio: float = 0.80
    max_zero_power_share: float = 0.50
    min_coverage: float = 0.50
    max_confirmed_share: float = 0.50
    max_history_jump: float = 3.0
    min_history_runs: int = 5
    max_evidence_age: str = ""
    refuse_on_maint_reservation: bool = True
    maint_grace: str = "60m"
    max_disrupted_share: float = 0.30
    max_unhealthy_nodes_share: float = 0.20
    max_slurm_latency_s: float = 10.0
    max_silent_nodes_share: float = 0.10
    max_agent_queue: int = 1000
    max_sched_cycle_s: float = 10.0
    storage_paths: list[str] = dataclasses.field(default_factory=list)
    storage_script: str = ""
    storage_timeout_s: float = 120.0
    storage_scan_procs: bool = False
    storage_refuse_on_warn: bool = False
    required_checks: list[str] = dataclasses.field(default_factory=list)
    status: status_page.StatusBounds = dataclasses.field(
        default_factory=status_page.StatusBounds)

    def __post_init__(self) -> None:
        """Refuse a bound that is NaN, infinite, of the wrong type, or out of its range."""
        for key in SHARES:
            settings.bounded(key, getattr(self, key), "a share from 0 to 1", 0, 1)
        for key in SECONDS:
            settings.bounded(key, getattr(self, key), "a number of seconds above 0", 0, above=True)
        for key in SWITCHES:
            settings.switch(key, getattr(self, key))
        settings.bounded("max_history_jump", self.max_history_jump, "a factor of 1 or more", 1)
        settings.bounded("min_history_runs", self.min_history_runs,
                         "a whole number from 1 to %d" % HISTORY_RUNS, 1, HISTORY_RUNS,
                         whole=True)
        settings.bounded("max_agent_queue", self.max_agent_queue, "a whole number, 0 or more", 0,
                         whole=True)
        settings.duration("maint_grace", self.maint_grace)
        settings.text("storage_script", self.storage_script)
        unknown = [name for name in settings.names("required_checks", self.required_checks)
                   if name not in CHECK_SCOPES]
        if unknown:
            raise settings.ConfigError(
                "required_checks names %s, which is not a check; the checks are %s"
                % (", ".join(repr(name) for name in unknown), ", ".join(CHECK_SCOPES)))
        if self.max_evidence_age != "":
            settings.duration("max_evidence_age", self.max_evidence_age, above=True)


def bounds_for(partition: str, table: dict | None = None) -> HealthBounds:
    table = settings.health_config() if table is None else table
    return settings.section(table, "health", HealthBounds, partition)


def every_bounds(table: dict | None = None) -> dict[str, HealthBounds]:
    """[health] and each [health.PARTITION] table, checked as :func:`bounds_for` checks one,
    by partition ("" for [health] itself)."""
    table = settings.health_config() if table is None else table
    return settings.every_section(table, "health", HealthBounds)


def evidence_limit(health: dict, bounds: HealthBounds) -> tuple[str, str]:
    if bounds.max_evidence_age:
        return bounds.max_evidence_age, "past [health] max_evidence_age of %s"
    return health.get("window", ""), "longer than the %s window it judged"


def stale(health: dict, bounds: HealthBounds | None = None) -> str | None:
    bounds = bounds_for(health.get("partition", "")) if bounds is None else bounds
    limit_text, because = evidence_limit(health, bounds)
    if not limit_text:
        return ("the sweep behind this does not say what window it judged, so its age "
                "cannot be bounded (expected window, or set [health] max_evidence_age)")
    age = records.age_of(health.get("swept_at", ""))
    if age is None:
        return ("the sweep behind this does not say when it ran, so its age cannot be "
                "bounded (expected swept_at)")
    from sgpu.scope.config import parse_duration
    if age > parse_duration(limit_text):
        return ("the sweep behind this is %s old, %s; a snapshot's verdict does not "
                "expire on its own, so re-sweep before canceling on it"
                % (records.as_words(age), because % limit_text))
    return None


def _share(part: int, whole: int) -> float | None:
    return None if not whole else part / float(whole)


CONFIRMED_COUNTER = "qualified_jobs"
GPU_CONFIRMED_COUNTER = "gpu_qualified_jobs"
EITHER_CONFIRMED_COUNTER = "either_qualified_jobs"
CPU_CONFIRMED_COUNTER = "cpu_qualified_jobs"
COUNTERS = {WASTEFUL: CONFIRMED_COUNTER, GPU_WASTEFUL: GPU_CONFIRMED_COUNTER,
            CPU_WASTEFUL: CPU_CONFIRMED_COUNTER}

CPU_COUNTS = ("cpu_good_jobs", "cpu_bad_jobs", "cpu_small_jobs", "cpu_candidates",
              CPU_CONFIRMED_COUNTER, "gpu_good_jobs", "gpu_bad_jobs", "good_jobs", "bad_jobs",
              "kind_refused_jobs", "cpu_slurm_jobs", "cpu_measured_jobs", "cpu_nodes_with_jobs",
              "cpu_silent_node_count", "cpu_history_runs")

CPU_BASE = "(h.cpu_good_jobs + h.cpu_bad_jobs + h.cpu_candidates)"

FLAGS = ("measured_ok", "identity_ok", "reservation_ok", "disruption_ok", "nodes_now_ok",
         "slurm_ok", "sched_ok")

COUNTS = ("slurm_jobs", "classified_jobs", "measured_jobs", "power_gpus", "zero_power_gpus",
          "wasteful_jobs", "gpu_wasteful_jobs", CONFIRMED_COUNTER, GPU_CONFIRMED_COUNTER,
          EITHER_CONFIRMED_COUNTER, "partition_nodes", "disrupted_nodes", "nodes_now_total",
          "unhealthy_nodes_now", "nodes_with_jobs", "silent_node_count", "unexpanded_jobs",
          "history_runs") + CPU_COUNTS

NULLABLE_COUNTS = ("window_end", "sched_agent_queue", "sched_last_cycle_us", "cpu_idle_count")

FIGURES = ("coverage", "slurm_latency_s", "history_median", "cpu_history_median")

UNNEEDED = ("measured_ok", "measure_problem", "coverage", "idle_rule")

NEEDED_LISTS = ("maint_reservations", "problem_nodes")


def counter_for(labels: Sequence[str] | None) -> str:
    """The snapshot's count of the jobs a round acting on ``labels`` acts on: those confirmed
    under one of them, so either one when both are listed."""
    chosen = set(acted_on(labels))
    if len(chosen) > 1:
        chosen.discard(CPU_WASTEFUL)
    return COUNTERS[chosen.pop()] if len(chosen) == 1 else EITHER_CONFIRMED_COUNTER


def acted_on(labels: Sequence[str] | None) -> list[str]:
    """The verdicts a round acts on: ``labels``, or wasteful alone when there are none."""
    return list(labels) if labels else [WASTEFUL]


def gate_labels() -> list[str]:
    """The labels the gate judges with: ``[kill] labels``, or wasteful when they cannot be read."""
    from . import kill_jobs
    try:
        return kill_jobs.kill_labels()
    except settings.ConfigError:
        return [WASTEFUL]


def _columns(db, table: str) -> set[str]:
    return {row[1] for row in db.execute("PRAGMA table_info(%s)" % table)}


EITHER_IN_STORE = ("(SELECT COUNT(*) FROM job_observations o WHERE o.run_id = h.run_id"
                   " AND o.partition = h.partition AND (o.qualified = 1 OR o.gpu_qualified = 1))")


def counted(db, column: str) -> str | None:
    """SQL counting ``column`` on a ``sweep_health h`` row, or None; the either count uses observations."""
    if column == EITHER_CONFIRMED_COUNTER:
        return EITHER_IN_STORE if "gpu_qualified" in _columns(db, "job_observations") else None
    return "h." + column if column in _columns(db, "sweep_health") else None


def history_rule(db) -> str:
    """SQL for the stored idle rule, with older rows belonging to all."""
    return ("COALESCE(NULLIF(h.idle_rule, ''), 'all')"
            if "idle_rule" in _columns(db, "sweep_health") else "'all'")


def history_median(db, partition: str, column: str = CONFIRMED_COUNTER,
                   idle_rule: str = "all") -> tuple[float | None, int]:
    """The median column share in the partition's last runs of idle_rule, and their number."""
    if db is None:
        return None, 0
    expression = counted(db, column)
    if expression is None:
        return None, 0
    rows = db.execute(
        "SELECT %s, h.classified_jobs FROM sweep_health h"
        " WHERE h.partition = ? AND h.classified_jobs > 0 AND %s = ?"
        " ORDER BY h.swept_at DESC LIMIT %d" % (expression, history_rule(db), HISTORY_RUNS),
        (partition, idle_rule)).fetchall()
    shares = [q / float(c) for q, c in rows if c]
    return (statistics.median(shares) if shares else None), len(shares)


def cpu_history_median(db: sqlite3.Connection | None, partition: str,
                       cpu_idle_count: int | None) -> tuple[float | None, int]:
    """The median CPU share for this partition and CPU idle count."""
    needed = {"cpu_qualified_jobs", "cpu_idle_count", "cpu_good_jobs",
              "cpu_bad_jobs", "cpu_candidates"}
    if db is None or not needed <= _columns(db, "sweep_health"):
        return None, 0
    rows = db.execute(
        "SELECT h.cpu_qualified_jobs, %s FROM sweep_health h"
        " WHERE h.partition = ? AND h.cpu_idle_count IS ? AND %s > 0"
        " ORDER BY h.swept_at DESC LIMIT %d" % (CPU_BASE, CPU_BASE, HISTORY_RUNS),
        (partition, cpu_idle_count)).fetchall()
    shares = [qualified / float(base) for qualified, base in rows]
    return (statistics.median(shares) if shares else None), len(shares)


class Outcome(NamedTuple):
    blocking: bool
    message: str
    unchecked: bool = False


def _refuse(message: str) -> Outcome:
    return Outcome(True, message)


def _note(message: str) -> Outcome:
    return Outcome(False, message)


def _unchecked(message: str) -> Outcome:
    return Outcome(False, message, True)


@dataclasses.dataclass
class Evidence:
    health: dict
    bounds: HealthBounds
    median: float | None = None
    runs: int = 0
    labels: Sequence[str] | None = None
    cpu_median: float | None = None
    cpu_runs: int = 0
    column: str = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        self.column = counter_for(self.labels)
        self.seen = _share(self.at("measured_jobs"), self.at("slurm_jobs"))
        self.dark = _share(self.at("zero_power_gpus"), self.at("power_gpus"))
        self.confirmed = _share(self.at(self.column), self.at("classified_jobs"))

    def at(self, key: str, default=0):
        return self.health.get(key, default)

    def confirms_any(self) -> bool:
        """Whether the snapshot counts a confirmed job among the verdicts the round acts on."""
        return any(self.at(COUNTERS[name]) for name in acted_on(self.labels))


def _absent(what: str) -> Outcome:
    return _refuse("the snapshot has no %s, so it cannot be ruled out" % what)


def _identity(e: Evidence) -> Outcome | None:
    if not e.health.get("identity_ok", False):
        return _refuse("squeue failed during the sweep, so names and accounts are blank "
                       "and never_kill cannot match an account")
    return None


def _series_ratio(e: Evidence) -> Outcome | None:
    if e.seen is None:
        if e.at("classified_jobs"):
            return _refuse("squeue listed no jobs while %d were measured"
                           % e.at("classified_jobs"))
        return _note("squeue reported no jobs, so there is nothing to compare against")
    if e.seen < e.bounds.min_series_ratio:
        return _refuse("series for %d of %d jobs squeue lists (%.0f%%, needs %.0f%%)"
                       % (e.at("measured_jobs"), e.at("slurm_jobs"),
                          e.seen * 100, e.bounds.min_series_ratio * 100))
    return None


def _cpu_series_ratio(e: Evidence) -> Outcome | None:
    for key in ("cpu_measured_jobs", "cpu_slurm_jobs"):
        if key not in e.health:
            return _absent(key)
    seen = _share(e.at("cpu_measured_jobs"), e.at("cpu_slurm_jobs"))
    if seen is None:
        return _note("squeue reported no CPU jobs, so there is nothing to compare against")
    if seen < e.bounds.min_series_ratio:
        return _refuse("CPU series for %d of %d jobs squeue lists (%.0f%%, needs %.0f%%)"
                       % (e.at("cpu_measured_jobs"), e.at("cpu_slurm_jobs"),
                          seen * 100, e.bounds.min_series_ratio * 100))
    return None


def _dark_gpus(e: Evidence) -> Outcome | None:
    """Each GPU's own mean power is judged, so neither a job's size nor its mean hides one."""
    if "power_gpus" not in e.health:
        return _absent("per-GPU power counts")
    if e.dark is None:
        return _unchecked("no GPU reported POWER_W, so liveness could not be checked")
    if e.dark > e.bounds.max_zero_power_share:
        return _refuse("%d of %d GPUs draw under %g W (%.0f%%, allowed %.0f%%); an idle "
                       "GPU still draws idle power, so this reads as an exporter fault"
                       % (e.at("zero_power_gpus"), e.at("power_gpus"),
                          e.at("alive_watts", 5.0), e.dark * 100,
                          e.bounds.max_zero_power_share * 100))
    return None


def _confirmed_share(e: Evidence) -> Outcome | None:
    """The share of classified jobs confirmed under the labels the round acts on."""
    if not any(name != CPU_WASTEFUL for name in acted_on(e.labels)):
        return _note("the round acts on no GPU class")
    if e.column not in e.health:
        return _absent("count of the jobs confirmed %s"
                       % " or ".join(acted_on(e.labels)))
    if e.confirmed is None:
        return _note("no jobs were classified")
    if e.confirmed > e.bounds.max_confirmed_share:
        return _refuse("%d of %d jobs confirmed wasteful (%.0f%%, allowed %.0f%% here)"
                       % (e.at(e.column), e.at("classified_jobs"),
                          e.confirmed * 100, e.bounds.max_confirmed_share * 100))
    return None


def _cpu_confirmed_share(e: Evidence) -> Outcome | None:
    for key in ("cpu_qualified_jobs", "cpu_good_jobs", "cpu_bad_jobs", "cpu_candidates"):
        if key not in e.health:
            return _absent(key)
    base = e.at("cpu_good_jobs") + e.at("cpu_bad_jobs") + e.at("cpu_candidates")
    share = _share(e.at("cpu_qualified_jobs"), base)
    if share is None:
        return _note("no CPU jobs were judged")
    if share > e.bounds.max_confirmed_share:
        return _refuse("%d of %d CPU jobs confirmed wasteful (%.0f%%, allowed %.0f%% here)"
                       % (e.at("cpu_qualified_jobs"), base, share * 100,
                          e.bounds.max_confirmed_share * 100))
    return None


def _coverage(e: Evidence) -> Outcome | None:
    """The coverage :func:`judged` found for the jobs the round acts on.

    A snapshot without ``coverage`` matched no observations, which :func:`judged` reports. One
    whose observations give no figure refuses while it counts jobs the round acts on.
    """
    coverage = e.health.get("coverage")
    if coverage is None and "coverage" in e.health and e.confirms_any():
        return _refuse("the observations of the confirmed jobs give no expected sample counts, "
                       "so their coverage cannot be judged; a gap reads as idle")
    if coverage is None:
        return _note("no coverage figure in the snapshot")
    if coverage < e.bounds.min_coverage:
        return _refuse("the confirmed jobs have %.0f%% of their expected samples (needs "
                       "%.0f%%); mostly gaps, and a gap reads as idle"
                       % (coverage * 100, e.bounds.min_coverage * 100))
    return None


def _history_jump(e: Evidence) -> Outcome | None:
    if not any(name != CPU_WASTEFUL for name in acted_on(e.labels)):
        return _note("the round acts on no GPU class")
    if e.median is None or e.runs < e.bounds.min_history_runs:
        return _unchecked("no history yet: %d run(s) recorded, %d needed"
                          % (e.runs, e.bounds.min_history_runs))
    if e.confirmed is not None and e.median > 0 \
            and e.confirmed > e.median * e.bounds.max_history_jump:
        return _refuse("confirmed share %.0f%% is %.1fx this partition's median of %.0f%% "
                       "over %d runs" % (e.confirmed * 100, e.confirmed / e.median,
                                         e.median * 100, e.runs))
    return None


def _cpu_history_jump(e: Evidence) -> Outcome | None:
    for key in ("cpu_qualified_jobs", "cpu_good_jobs", "cpu_bad_jobs", "cpu_candidates",
                "cpu_idle_count"):
        if key not in e.health:
            return _absent(key)
    base = e.at("cpu_good_jobs") + e.at("cpu_bad_jobs") + e.at("cpu_candidates")
    share = _share(e.at("cpu_qualified_jobs"), base)
    if share is None:
        return _note("no CPU jobs were judged")
    if e.cpu_median is None or e.cpu_runs < e.bounds.min_history_runs:
        return _unchecked("no CPU history yet: %d run(s) recorded, %d needed"
                          % (e.cpu_runs, e.bounds.min_history_runs))
    if e.cpu_median > 0 and share > e.cpu_median * e.bounds.max_history_jump:
        return _refuse("CPU confirmed share %.0f%% is %.1fx this partition's median of %.0f%% "
                       "over %d runs" % (share * 100, share / e.cpu_median,
                                         e.cpu_median * 100, e.cpu_runs))
    return None


def _clock(epoch) -> str:
    return _epoch.formatted("%Y-%m-%d %H:%M", epoch) or "?"


def _maint_reservation(e: Evidence) -> Outcome | None:
    if "reservation_ok" not in e.health:
        return _absent("maintenance-reservation check")
    if not e.bounds.refuse_on_maint_reservation:
        return None
    if not e.health["reservation_ok"]:
        return _refuse("scontrol show reservation failed during the sweep, so a maintenance "
                       "window could not be ruled out")
    from sgpu.scope.config import parse_duration
    end = e.health.get("window_end")
    window = e.health.get("window")
    if end is None or not window:
        return _refuse("the snapshot does not say which window it judged, so a maintenance "
                       "window could not be ruled out")
    start = end - parse_duration(window) - parse_duration(e.bounds.maint_grace)
    hits = [r for r in e.health.get("maint_reservations") or []
            if r["start"] <= end and (r.get("end") is None or r["end"] >= start)]
    if hits:
        return _refuse("maintenance reservation %s overlaps the %s window (or ended within "
                       "the %s grace); jobs stall during maintenance and read as idle"
                       % (", ".join("%s (%s - %s)"
                                    % (r["name"], _clock(r["start"]),
                                       "open" if r.get("end") is None else _clock(r["end"]))
                                    for r in hits),
                          window, e.bounds.maint_grace))
    return None


def _partition_disruption(e: Evidence) -> Outcome | None:
    if "disruption_ok" not in e.health:
        return _absent("node-disruption check")
    total = e.at("partition_nodes")
    if not e.health["disruption_ok"] or not total:
        return _refuse("the partition's nodes or their events could not be read during the "
                       "sweep, so an outage could not be ruled out")
    down = e.at("disrupted_nodes")
    if down / float(total) >= e.bounds.max_disrupted_share:
        return _refuse("%d of %d nodes in %s (%.0f%%) went down or drained during the %s "
                       "window, allowed under %.0f%%"
                       % (down, total, e.health.get("partition", "the partition"),
                          100.0 * down / total, e.health.get("window", ""),
                          e.bounds.max_disrupted_share * 100))
    return None


def _nodes_now(e: Evidence) -> Outcome | None:
    if "nodes_now_ok" not in e.health:
        return _absent("current-node-state check")
    total = e.at("nodes_now_total")
    if not e.health["nodes_now_ok"] or not total:
        return _refuse("node states could not be read during the sweep (sinfo or scontrol "
                       "gave no usable answer), so a node outage could not be ruled out")
    bad = e.at("unhealthy_nodes_now")
    if bad / float(total) >= e.bounds.max_unhealthy_nodes_share:
        return _refuse("%d of %d nodes in %s are down, draining or not responding (%.0f%%, "
                       "allowed under %.0f%%)"
                       % (bad, total, e.health.get("partition", "the partition"),
                          100.0 * bad / total, e.bounds.max_unhealthy_nodes_share * 100))
    return None


def _slurm_control(e: Evidence) -> Outcome | None:
    if "slurm_ok" not in e.health:
        return _absent("slurmctld check")
    if not e.health["slurm_ok"]:
        return _refuse("scontrol ping failed during the sweep, so slurmctld state is unknown")
    latency = e.health.get("slurm_latency_s")
    if latency is not None and latency > e.bounds.max_slurm_latency_s:
        return _refuse("slurmctld took %.1f s to answer (allowed %.1f s); squeue and job "
                       "states cannot be trusted while it is slow"
                       % (latency, e.bounds.max_slurm_latency_s))
    return None


def _probe(one: dict) -> tuple[str, str]:
    """A storage check's answer, ``ok``, ``warn``, ``crit`` or ``unknown``, and what it said.

    Only the script's own answers count: exit 0 with no CRIT line, exit 1 with a WARN line,
    and exit 2. A timeout, a signal, any other exit status, or findings that disagree with
    the exit status leave the path's health unknown.
    """
    code = one.get("exit")
    crit, warn = list(one.get("crit") or []), list(one.get("warn") or [])
    if isinstance(code, bool) or not isinstance(code, int):
        return "unknown", "; ".join(crit) or "the check gave no exit status"
    if code < 0:
        return "unknown", "the check was ended by signal %d" % -code
    if code == 2:
        return "crit", "; ".join(crit) or "the check exited 2 without a CRIT line"
    if code == 1 and warn and not crit:
        return "warn", "; ".join(warn)
    if code == 0 and not crit:
        return "ok", ""
    if code in (0, 1):
        return "unknown", ("the check exited %d with %s, which disagree"
                           % (code, "a CRIT line" if crit else "no WARN line"))
    return "unknown", "the check exited %d, which is not 0, 1 or 2" % code


def _storage(e: Evidence) -> Outcome | None:
    if not e.bounds.storage_paths:
        return _unchecked("no [health] storage_paths set, so storage was not checked")
    status = e.health.get("storage_status")
    if status is None:
        return _refuse("the snapshot has no storage check but [health] storage_paths is set")
    found: dict[str, list[str]] = {"crit": [], "unknown": [], "warn": []}
    for path in e.bounds.storage_paths:
        one = status.get(path)
        answer, said = _probe(one) if isinstance(one, dict) else ("unknown", "not checked")
        if answer != "ok":
            found[answer].append("%s: %s" % (path, said[:300]))
    refused = (["storage is unhealthy: %s" % " | ".join(found["crit"])] if found["crit"] else [])
    if found["unknown"]:
        refused.append("storage health is unknown: %s" % " | ".join(found["unknown"]))
    if refused:
        return _refuse("%s; stalled jobs read as idle" % "; ".join(refused))
    if found["warn"]:
        message = "storage has warnings: %s" % " | ".join(found["warn"])
        return _refuse(message) if e.bounds.storage_refuse_on_warn else _note(message)
    return None


def _silent_nodes(e: Evidence) -> Outcome | None:
    if "silent_nodes" not in e.health:
        return _absent("silent-node check")
    if "unexpanded_jobs" not in e.health:
        return _absent("count of GPU jobs whose node lists could not be expanded")
    unexpanded = e.at("unexpanded_jobs")
    if unexpanded:
        return _refuse("the node lists of %d GPU job(s) could not be expanded (scontrol failed "
                       "or timed out), so silent nodes cannot be counted" % unexpanded)
    total = e.at("nodes_with_jobs")
    if not total:
        return _note("no node had a job, so silent nodes could not be judged")
    silent = e.at("silent_node_count")
    if silent / float(total) >= e.bounds.max_silent_nodes_share:
        return _refuse("%d of %d nodes with jobs reported no GPU metrics (%.0f%%, allowed "
                       "under %.0f%%); an exporter or scrape fault reads as idle"
                       % (silent, total, 100.0 * silent / total,
                          e.bounds.max_silent_nodes_share * 100))
    return None


def _cpu_silent_nodes(e: Evidence) -> Outcome | None:
    for key in ("cpu_silent_nodes", "cpu_silent_node_count", "cpu_nodes_with_jobs"):
        if key not in e.health:
            return _absent(key)
    total = e.at("cpu_nodes_with_jobs")
    if not total:
        return _note("no node had a CPU job, so silent nodes could not be judged")
    silent = e.at("cpu_silent_node_count")
    if silent / float(total) >= e.bounds.max_silent_nodes_share:
        return _refuse("%d of %d nodes with CPU jobs reported no CPU metrics (%.0f%%, allowed "
                       "under %.0f%%): %s; an exporter or scrape fault reads as idle"
                       % (silent, total, 100.0 * silent / total,
                          e.bounds.max_silent_nodes_share * 100,
                          ", ".join(e.at("cpu_silent_nodes"))))
    return None


def _scheduler(e: Evidence) -> Outcome | None:
    if "sched_ok" not in e.health:
        return _absent("scheduler-load check")
    if not e.health["sched_ok"]:
        return _unchecked("sdiag gave no figures, so scheduler load was not checked")
    queue = e.health.get("sched_agent_queue")
    cycle = e.health.get("sched_last_cycle_us")
    if queue is not None and queue > e.bounds.max_agent_queue:
        return _refuse("slurmctld agent queue holds %d requests (allowed %d); job state "
                       "is lagging" % (queue, e.bounds.max_agent_queue))
    if cycle is not None and cycle / 1e6 > e.bounds.max_sched_cycle_s:
        return _refuse("the last scheduler cycle took %.1f s (allowed %.1f s)"
                       % (cycle / 1e6, e.bounds.max_sched_cycle_s))
    return None


def _status_page(e: Evidence) -> Outcome | None:
    entries = status_page.listed(e.bounds.status, e.health.get("partition", ""))
    if not entries:
        return _unchecked(
            "no [health.status] components apply here, so the status page was not read")
    status = e.health.get("status_page")
    if status is None:
        return _absent("status-page check")
    if not status.get("ok"):
        message = "the status page at %s could not be read" % e.bounds.status.url
        return _refuse(message) if e.bounds.status.required else _unchecked(message)
    from sgpu.scope.config import parse_duration
    window = e.health.get("window")
    lead = (parse_duration(window) if window else 0) + parse_duration(e.bounds.maint_grace)
    refusals, notes = status_page.problems(status, entries,
                                           e.health.get("window_end") or int(time.time()), lead,
                                           e.bounds.status.required)
    if refusals:
        return _refuse("%s; a service the job depends on is down or in an unknown state, so a "
                       "stall reads as idle%s"
                       % ("; ".join(refusals), " (" + "; ".join(notes) + ")" if notes else ""))
    if notes:
        return _note("status page: %s" % "; ".join(notes))
    return None


NAMED_CHECKS: tuple[tuple[str, str, Callable[[Evidence], Outcome | None]], ...] = (
    ("identity", PARTITION, _identity),
    ("series_ratio", PARTITION, _series_ratio),
    ("cpu_series_ratio", PARTITION, _cpu_series_ratio),
    ("dark_gpus", PARTITION, _dark_gpus),
    ("confirmed_share", PARTITION, _confirmed_share),
    ("cpu_confirmed_share", PARTITION, _cpu_confirmed_share),
    ("coverage", PARTITION, _coverage),
    ("history_jump", PARTITION, _history_jump),
    ("cpu_history_jump", PARTITION, _cpu_history_jump),
    ("maint_reservation", CLUSTER, _maint_reservation),
    ("partition_disruption", PARTITION, _partition_disruption),
    ("nodes_now", PARTITION, _nodes_now),
    ("slurm_control", CLUSTER, _slurm_control),
    ("scheduler", CLUSTER, _scheduler),
    ("silent_nodes", PARTITION, _silent_nodes),
    ("cpu_silent_nodes", PARTITION, _cpu_silent_nodes),
    ("storage", CLUSTER, _storage),
    ("status_page", CLUSTER, _status_page),
)

CHECK_SCOPES = {name: scope for name, scope, _check in NAMED_CHECKS}


def _count(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _figure(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0)


def _text(value) -> bool:
    return isinstance(value, str)


def _flag(value) -> bool:
    return isinstance(value, bool)


def _table(value) -> bool:
    return isinstance(value, dict)


def _names(value) -> bool:
    return isinstance(value, list) and all(isinstance(one, str) for one in value)


def _or_null(fits):
    return lambda value: value is None or fits(value)


def _duration(value) -> bool:
    from sgpu.scope.config import parse_duration
    from sgpu.scope.errors import ScopeError
    if not isinstance(value, str):
        return False
    try:
        parse_duration(value)
    except ScopeError:
        return False
    return True


WHOLE = "a whole number, 0 or more"

FIELDS = ((("partition", "run_id"), "a string", _text),
          (("idle_rule",), '"all" or "any"', lambda value: value in ("all", "any")),
          (("window",), 'a duration such as "180m"', _duration),
          (("swept_at",), 'a UTC time such as "2026-11-11T12:00:00Z"', records.is_instant),
          (("measure_problem",), "a string, or null", _or_null(_text)),
          (("judged_labels", "silent_nodes", "cpu_silent_nodes"), "a list of names", _names),
          (FLAGS, "true or false", _flag),
          (COUNTS, WHOLE, _count),
          (NULLABLE_COUNTS, WHOLE + ", or null", _or_null(_count)),
          (FIGURES, "a finite number, 0 or more, or null", _or_null(_figure)))

RESERVATION_FIELDS = (("name", "a string", _text, True),
                      ("start", WHOLE, _count, True),
                      ("end", WHOLE + ", or null", _or_null(_count), False))

MAINTENANCE_FIELDS = (("name", "a string, or null", _or_null(_text), False),
                      ("start", WHOLE, _count, True),
                      ("end", WHOLE + ", or null", _or_null(_count), True))

CHECK_FIELDS = (("check", "a string", _text, True),
                ("scope", "cluster or partition", lambda value: value in SCOPES, True),
                ("outcome", "pass, refused, note or unchecked",
                 lambda value: value in OUTCOMES, True),
                ("message", "a string", _text, True))

PAGE_FIELDS = (("ok", "true or false", _flag, True),
               ("components", "an object", _table, False),
               ("maintenance", "an object", _table, False),
               ("missing", "a list of names", _names, False),
               ("unreadable", "a list of names", _names, False),
               ("incidents", "a list of incidents, or null", _or_null(_names), False))


def _wrong(where: str, value, what: str) -> str:
    return _cliutil.redact_credentials(
        "%s is %s, not %s" % (where, json.dumps(value, default=repr), what))


def _object(where: str, value, fields) -> list[str]:
    """Each field of the object ``value`` of the wrong type, or missing while its reader needs it."""
    if not isinstance(value, dict):
        return [_wrong(where, value, "an object")]
    found = []
    for key, what, fits, needed in fields:
        if key not in value:
            if needed:
                found.append("%s.%s is missing" % (where, key))
        elif not fits(value[key]):
            found.append(_wrong("%s.%s" % (where, key), value[key], what))
    return found


def _objects(where: str, value, fields) -> list[str]:
    if not isinstance(value, list):
        return [_wrong(where, value, "a list")]
    return [one for index, item in enumerate(value)
            for one in _object("%s[%d]" % (where, index), item, fields)]


def _page_fields(page) -> list[str]:
    """The fields of a ``status_page`` record of the wrong type, its components' states and
    maintenance windows included."""
    found = _object("status_page", page, PAGE_FIELDS)
    if not isinstance(page, dict):
        return found
    components = page.get("components")
    if isinstance(components, dict):
        found += [_wrong("status_page.components.%s" % name, states,
                         "a status or a list of statuses")
                  for name, states in components.items()
                  if not (isinstance(states, str) or _names(states))]
    maintenance = page.get("maintenance")
    if isinstance(maintenance, dict):
        found += [one for name, windows in maintenance.items()
                  for one in _objects("status_page.maintenance.%s" % name, windows,
                                      MAINTENANCE_FIELDS)]
    return found


def _node_reasons(value) -> list[str]:
    if not isinstance(value, dict):
        return [_wrong("problem_nodes", value, "an object")]
    return [_wrong("problem_nodes.%s" % node, reasons, "a list of reasons")
            for node, reasons in value.items() if not _names(reasons)]


AT_MOST = (("measured_jobs", ("classified_jobs",)),
           ("wasteful_jobs", ("measured_jobs",)),
           ("gpu_wasteful_jobs", ("classified_jobs",)),
           (CONFIRMED_COUNTER, ("wasteful_jobs",)),
           (GPU_CONFIRMED_COUNTER, ("gpu_wasteful_jobs",)),
           (CONFIRMED_COUNTER, (EITHER_CONFIRMED_COUNTER,)),
           (GPU_CONFIRMED_COUNTER, (EITHER_CONFIRMED_COUNTER,)),
           (EITHER_CONFIRMED_COUNTER, (CONFIRMED_COUNTER, GPU_CONFIRMED_COUNTER)),
           (EITHER_CONFIRMED_COUNTER, ("classified_jobs",)),
           ("zero_power_gpus", ("power_gpus",)),
           ("disrupted_nodes", ("partition_nodes",)),
           ("unhealthy_nodes_now", ("nodes_now_total",)),
           ("silent_node_count", ("nodes_with_jobs",)),
           ("unexpanded_jobs", ("slurm_jobs",)),
           ("cpu_qualified_jobs", ("cpu_candidates",)),
           ("cpu_small_jobs", ("cpu_bad_jobs",)),
           ("cpu_measured_jobs", ("cpu_slurm_jobs",)),
           ("cpu_silent_node_count", ("cpu_nodes_with_jobs",)))

NAMED_NODES = (("unhealthy_nodes_now", "problem_nodes", lambda value: not _node_reasons(value)),
               ("silent_node_count", "silent_nodes", _names),
               ("cpu_silent_node_count", "cpu_silent_nodes", _names))


def _at_odds(health: dict) -> list[str]:
    """Each count of ``health`` that contradicts another, among the counts of the right type.

    The sweep and the gate write each pair in :data:`AT_MOST` in step: a job is measured only
    when it is classified, wasteful only when it is measured, confirmed only under the label
    it is confirmed for, and a GPU, a node or a job counts in a part only when it counts in
    the whole. ``unhealthy_nodes_now`` and ``silent_node_count`` are the number of nodes
    ``problem_nodes`` and ``silent_nodes`` name, and the gate writes ``history_median`` exactly
    when it read a run, of at most :data:`HISTORY_RUNS`. A snapshot whose counts contradict
    these was not written by them, and its checks would judge a share that is no share, as
    confirmed jobs among no classified ones read as no job classified.
    """
    counted = {key: health[key] for key in COUNTS if key in health and _count(health[key])}
    found = []
    for part, wholes in AT_MOST:
        if part not in counted or any(whole not in counted for whole in wholes):
            continue
        total = sum(counted[whole] for whole in wholes)
        if counted[part] > total:
            found.append("%s is %d, more than %s%s (%d)"
                         % (part, counted[part], " and ".join(wholes),
                            " together" if len(wholes) > 1 else "", total))
    for key, names, fits in NAMED_NODES:
        if key in counted and fits(health.get(names)) and counted[key] != len(health[names]):
            found.append("%s is %d, but %s names %d node(s)"
                         % (key, counted[key], names, len(health[names])))
    for prefix in ("", "cpu_"):
        runs_key, median_key = prefix + "history_runs", prefix + "history_median"
        runs = counted.get(runs_key)
        if runs is not None and runs > HISTORY_RUNS:
            found.append("%s is %d, more than the %d runs the gate reads"
                         % (runs_key, runs, HISTORY_RUNS))
        median = health.get(median_key)
        if (runs is not None and median_key in health and _or_null(_figure)(median)
                and (median is None) != (runs == 0)):
            found.append("%s is %s while %s is %d; the gate writes a median "
                         "exactly when it read a run"
                         % (median_key, json.dumps(median), runs_key, runs))
    return found


def malformed(health: dict) -> list[str]:
    """Why the snapshot cannot be judged: each wrong field and each count that contradicts another."""
    found = [_wrong(key, health[key], what) for keys, what, fits in FIELDS for key in keys
             if key in health and not fits(health[key])]
    if "maint_reservations" in health:
        found += _objects("maint_reservations", health["maint_reservations"],
                          RESERVATION_FIELDS)
    if "checks" in health:
        found += _objects("checks", health["checks"], CHECK_FIELDS)
    if "status_page" in health:
        found += _page_fields(health["status_page"])
    if "problem_nodes" in health:
        found += _node_reasons(health["problem_nodes"])
    found += _at_odds(health)
    return ["the snapshot is malformed: %s" % one for one in found]


def unmeasured(health: dict) -> str | None:
    """Why the sweep measured none of the partition's jobs, as a refusal; None if it measured.

    A snapshot written before the sweep recorded this is taken as measured.
    """
    if health.get("measured_ok", True):
        return None
    return ("the sweep measured none of this partition's jobs: %s"
            % (health.get("measure_problem") or "no reason was recorded"))


def _entry(check: str, scope: str, outcome: str, message: str = "") -> dict:
    return {"check": check, "scope": scope, "outcome": outcome, "message": message}


def _snapshot_refusals(reasons: list[str]) -> list[dict]:
    return [_entry("snapshot", PARTITION, REFUSED, reason) for reason in reasons]


def _examined_check(name: str, scope: str, check: Callable[[Evidence], Outcome | None],
                    evidence: Evidence) -> dict:
    found = check(evidence)
    if found is None:
        return _entry(name, scope, PASS)
    if found.blocking:
        return _entry(name, scope, REFUSED, found.message)
    if not found.unchecked:
        return _entry(name, scope, NOTE, found.message)
    if name in evidence.bounds.required_checks:
        return _entry(name, scope, REFUSED,
                      "%s is in [health] required_checks but did not run: %s"
                      % (name, found.message))
    return _entry(name, scope, UNCHECKED, found.message)


def examine(health: dict, bounds: HealthBounds, median: float | None = None, runs: int = 0,
            labels: Sequence[str] | None = None, *, cpu_median: float | None = None,
            cpu_runs: int = 0) -> list[dict]:
    """Outcomes in NAMED_CHECKS order; a malformed or unmeasured snapshot gets only its refusals."""
    wrong = malformed(health)
    if wrong:
        return _snapshot_refusals(wrong)
    refused = unmeasured(health)
    if refused is not None:
        return [_entry("measured", PARTITION, REFUSED, refused)]
    evidence = Evidence(health, bounds, median, runs, labels, cpu_median, cpu_runs)
    return [_examined_check(name, scope, check, evidence) for name, scope, check in NAMED_CHECKS
            if not name.startswith("cpu_") or CPU_WASTEFUL in acted_on(labels)]


def verdict_of(checks: list[dict]) -> tuple[bool, list[str], list[str]]:
    """(healthy, refused messages, note and unchecked messages), each in the order of ``checks``."""
    reasons = [one["message"] for one in checks if one["outcome"] == REFUSED]
    notes = [one["message"] for one in checks if one["outcome"] in (NOTE, UNCHECKED)]
    return not reasons, reasons, notes


def judge(health: dict, bounds: HealthBounds,
          median: float | None = None, runs: int = 0,
          labels: Sequence[str] | None = None, *, cpu_median: float | None = None,
          cpu_runs: int = 0) -> tuple[bool, list[str], list[str]]:
    """The verdict of :func:`examine`: (healthy, blocking reasons, notes)."""
    return verdict_of(examine(health, bounds, median, runs, labels,
                             cpu_median=cpu_median, cpu_runs=cpu_runs))


def missing(health: dict) -> list[str]:
    """The fields that the gate's checks read and a snapshot the gate judged healthy lacks.

    The sweep writes every field :func:`malformed` checks, ``maint_reservations`` and
    ``problem_nodes``, and the gate adds ``judged_labels``, ``history_median`` and
    ``history_runs``. Only a sweep that measured nothing writes ``measured_ok`` and
    ``measure_problem``, and the gate leaves out ``coverage`` when the sweep counted no
    wasteful job, so those can be absent. A check reads most of the others as 0 or none when
    they are absent, which can pass.
    """
    optional = UNNEEDED + CPU_COUNTS + ("cpu_idle_count", "cpu_history_median", "cpu_silent_nodes")
    needed = [key for keys, _what, _fits in FIELDS for key in keys if key not in optional]
    needed += NEEDED_LISTS
    cpu = CPU_WASTEFUL in acted_on(health.get("judged_labels"))
    if cpu:
        needed += ["cpu_good_jobs", "cpu_bad_jobs", "cpu_candidates", "cpu_qualified_jobs",
                   "cpu_slurm_jobs", "cpu_measured_jobs", "cpu_idle_count", "cpu_nodes_with_jobs",
                   "cpu_silent_nodes", "cpu_silent_node_count", "cpu_history_median", "cpu_history_runs"]
    if not (health.get("wasteful_jobs") == 0 and health.get("gpu_wasteful_jobs") == 0
            and (not cpu or health.get("cpu_candidates") == 0)):
        needed.append("coverage")
    return [key for key in needed if key not in health]


def _listed(names: list[str], shown: int = 6) -> str:
    if len(names) <= shown:
        return ", ".join(names)
    return "%s and %d more" % (", ".join(names[:shown]), len(names) - shown)


def judged_again(health: dict, bounds: HealthBounds) -> list[str]:
    """Why the gate, judging ``health`` again with ``bounds``, would not find it healthy;
    empty when it would.

    The kill stage asks this of a snapshot that reads healthy, so that one changed or cut
    short after the gate judged it is refused. It is judged for the labels it was judged for,
    on the history figures the gate wrote into it. One that lacks a field the checks read
    (see :func:`missing`), or names a label the gate does not know, is refused for that.
    """
    wrong = malformed(health)
    if wrong:
        return wrong
    gone = missing(health)
    if gone:
        return ["the snapshot has no %s, which the gate's checks read, so it cannot be "
                "judged again" % _listed(gone)]
    unknown = [name for name in health["judged_labels"] if name not in COUNTERS]
    if unknown:
        return ["the snapshot was judged for %s, which the gate does not know"
                % ", ".join(repr(name) for name in unknown)]
    _healthy, reasons, _notes = judge(health, bounds, health["history_median"],
                                      health["history_runs"], health["judged_labels"],
                                      cpu_median=health.get("cpu_history_median"),
                                      cpu_runs=health.get("cpu_history_runs", 0))
    return reasons


def coverage_of(observations: list[dict], labels: Sequence[str] | None = None) -> float | None:
    """The median share of expected samples over the observations a round acting on
    ``labels`` would act on, each confirmed under one of them; None when they give none."""
    wanted = [QUALIFIER[name] for name in acted_on(labels)]
    ratios = []
    for record in observations:
        if not any(record.get(qualifier) for qualifier in wanted):
            continue
        for row in record.get("verdict_metrics", []):
            expected = row.get("expected")
            if expected:
                ratios.append(min(1.0, (row.get("n") or 0) / float(expected)))
    return statistics.median(ratios) if ratios else None


def _run_observations(health: dict, sources: Sequence[tuple[str, list[dict]]],
                      labels: Sequence[str] | None = None
                      ) -> tuple[list[dict] | None, str]:
    """The observations of the snapshot's own run among ``sources``, or why none can be used.

    Each source, a name and its records, counts only for its records of the snapshot's run_id.
    Such records of another partition, or two sources that hold the run differently, are
    refused. A sweep that counted no wasteful job wrote no observations, so none are needed.
    """
    run_id, partition = health.get("run_id"), health.get("partition")
    if not run_id or not partition:
        return None, ("the snapshot does not say which run and partition it is (expected run_id "
                      "and partition), so no observations can be matched to it")
    copies = []
    for name, found in sources:
        mine = [r for r in found if r.get("run_id") == run_id]
        strays = sorted({str(r.get("partition")) for r in mine} - {partition})
        if strays:
            return None, ("the observations of run %s in %s name partition %s, not %s, so they "
                          "cannot be judged with this snapshot"
                          % (run_id, name, ", ".join(strays), partition))
        if mine:
            copies.append((name, mine))
    if len(copies) > 1 and copies[0][1] != copies[1][1]:
        return None, ("%s and %s hold different observations of run %s, so its coverage cannot "
                      "be told" % (copies[0][0], copies[1][0], run_id))
    if copies:
        return copies[0][1], ""
    if (health.get("wasteful_jobs") == 0 and health.get("gpu_wasteful_jobs") == 0
            and (CPU_WASTEFUL not in acted_on(labels) or health.get("cpu_candidates") == 0)):
        return None, ""
    return None, ("no observations of run %s were found in %s, so its coverage cannot be "
                  "judged; another run's never stands in for it"
                  % (run_id, " or ".join(name for name, _found in sources)))


def examined(health: dict, bounds: HealthBounds, sources: Sequence[tuple[str, list[dict]]],
             median: float | None = None, runs: int = 0,
             labels: Sequence[str] | None = None, *, cpu_median: float | None = None,
             cpu_runs: int = 0) -> list[dict]:
    """:func:`examine` with coverage recomputed from the run's own ``sources``; mismatches refuse first."""
    health.pop("coverage", None)
    wrong = malformed(health)
    if wrong:
        return _snapshot_refusals(wrong)
    observed, problem = _run_observations(health, sources, labels)
    if observed is not None:
        health["coverage"] = coverage_of(observed, labels)
    checks = examine(health, bounds, median, runs, labels, cpu_median=cpu_median, cpu_runs=cpu_runs)
    if problem:
        checks.insert(0, _entry("observations", PARTITION, REFUSED, problem))
    return checks


def judged(health: dict, bounds: HealthBounds, sources: Sequence[tuple[str, list[dict]]],
           median: float | None = None, runs: int = 0,
           labels: Sequence[str] | None = None, *, cpu_median: float | None = None,
           cpu_runs: int = 0) -> tuple[bool, list[str], list[str]]:
    """The verdict of :func:`examined`."""
    return verdict_of(examined(health, bounds, sources, median, runs, labels,
                              cpu_median=cpu_median, cpu_runs=cpu_runs))


def read_snapshot(path: str) -> tuple[dict, str | None]:
    """The snapshot at ``path``, or an empty one with why it cannot be judged: it cannot be
    read, its text is not JSON, or its JSON is not an object."""
    try:
        with open(path) as handle:
            found = json.load(handle)
    except OSError as exc:
        return {}, ("the snapshot could not be read (%s), so it cannot be judged"
                    % (exc.strerror or exc))
    except ValueError as exc:
        return {}, ("the snapshot is not valid JSON (%s), so it cannot be judged"
                    % _cliutil.redact_credentials(str(exc)))
    if not isinstance(found, dict):
        return {}, ("the snapshot is %s, not a JSON object, so it cannot be judged"
                    % _cliutil.redact_credentials(json.dumps(found))[:80])
    return found, None


def gate(path: str, db=None, table: dict | None = None,
         labels: Sequence[str] | None = None, history: str = "") -> dict:
    """Judges the snapshot at ``path`` and writes the judgment into it.

    A file that cannot be read, or whose text is not a JSON object, is replaced by a refusal
    that says why, so it is judged unhealthy rather than left unjudged. ``history``, when
    given, is why the store's earlier runs could not be read, and refuses the snapshot. When
    an observation file cannot be looked up or read, or the judgment cannot be written, as
    over a directory, the OSError is raised and no partial file is left.
    """
    health, unreadable = read_snapshot(path)
    partition = health.get("partition", "")
    partition = partition if isinstance(partition, str) else ""
    bounds = bounds_for(partition, table)
    median, runs = None, 0
    cpu_median, cpu_runs = None, 0
    if unreadable:
        checks = _snapshot_refusals([unreadable])
    else:
        artifact = path[:-len(".health.json")] + ".jsonl"
        sources = [(os.path.basename(candidate),
                    records.read_jsonl(candidate) if records.present(candidate) else [])
                   for candidate in (artifact + settings.LOADED_SUFFIX, artifact)]
        idle_rule = health.get("idle_rule", "all")
        if isinstance(idle_rule, str) and any(name != CPU_WASTEFUL for name in acted_on(labels)):
            median, runs = history_median(db, partition, counter_for(labels), idle_rule)
        if CPU_WASTEFUL in acted_on(labels) and _or_null(_count)(health.get("cpu_idle_count")):
            cpu_median, cpu_runs = cpu_history_median(db, partition, health.get("cpu_idle_count"))
        checks = examined(health, bounds, sources, median, runs, labels,
                          cpu_median=cpu_median, cpu_runs=cpu_runs)
        if history:
            checks.insert(0, _entry("history", PARTITION, REFUSED, history))
    healthy, reasons, notes = verdict_of(checks)
    health.update({
        "checks": checks,
        "healthy": healthy,
        "judged_labels": sorted(labels) if labels else [WASTEFUL],
        "reasons": reasons,
        "notes": notes,
        "bounds": dataclasses.asdict(bounds),
        "history_median": median,
        "history_runs": runs,
        "judged_at": records.utcnow(),
    })
    if CPU_WASTEFUL in acted_on(labels):
        health.update(cpu_history_median=cpu_median, cpu_history_runs=cpu_runs)
    records.write_atomic(path, json.dumps(health, indent=2, sort_keys=True) + "\n")
    return health


@dataclasses.dataclass(frozen=True)
class HealthGateArgs:
    snapshots: tuple[str, ...] = ()
    db: str = ""


HISTORY_UNREAD = ("the store %s could not be read for this partition's earlier runs (%s), so a "
                  "confirmed share far above theirs could not be ruled out")


def history_store(path: str) -> tuple[sqlite3.Connection | None, str]:
    """The store at ``path`` opened for the history check, or None and why it cannot be.

    Only a store that does not exist holds no history, with no reason: one that cannot be
    looked up, opened or read is never taken for a store without earlier runs.
    """
    db = None
    try:
        if not path or not records.present(path):
            return None, ""
        db = sqlite3.connect(_cliutil.sqlite_uri(path, read_only=True,
                                                 nolock=settings.needs_nolock(path)), uri=True)
        db.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()
    except (OSError, sqlite3.Error) as exc:
        if db is not None:
            db.close()
        return None, HISTORY_UNREAD % (path, exc)
    return db, ""


def run_from(args: "HealthGateArgs") -> int:
    db, unread = history_store(args.db)
    status = 0
    try:
        for path in args.snapshots:
            if not os.path.exists(path):
                print("health-gate: no %s; the sweep recorded no health for it"
                      % os.path.basename(path), file=sys.stderr)
                status = 1
                continue
            try:
                health = gate(path, db, labels=gate_labels(), history=unread)
            except OSError as exc:
                print("health-gate: %s was not judged (%s); nothing may act on its sweep"
                      % (os.path.basename(path), exc), file=sys.stderr)
                status = 1
                continue
            mark = "healthy" if health["healthy"] else "unhealthy"
            named = health.get("partition")
            print("health-gate: %s; %s" % (_cliutil.redact_path(named)
                                           if isinstance(named, str) and named
                                           else os.path.basename(path), mark), file=sys.stderr)
            for reason in health["reasons"]:
                print("  refused: %s" % reason, file=sys.stderr)
            for note in health["notes"]:
                print("  note   : %s" % note, file=sys.stderr)
    finally:
        if db is not None:
            db.close()
    return status


def main(argv=None) -> int:
    from sgpu.sweep import cli
    return cli.invoke(argv, command="health-gate")
