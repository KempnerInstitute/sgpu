import fnmatch
import os
import re
import sys
import textwrap
import time
from collections import Counter
from collections.abc import Collection
from typing import NamedTuple

from sgpu import _cliutil, _whole

from . import config, source
from .cpu import CGROUP_METRICS
from .dcgm import METRICS as GPU_METRICS
from .errors import ScopeError
from .ownership import job_id
from .running import requested_gpus
from .slurm import UNFINISHED_STATES, expand_nodelist, run_capture

OK = "ok"
ABSENT = "absent"
NEW = "new"
FAIL = "FAIL"
WARN = "warn"

RETENTION_LADDER_DAYS = (730, 365, 180, 90, 60, 30, 14, 7, 1)

SAMPLE_WINDOWS = ("now-2hours", "now-2days")

FAMILY_PREFIXES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("cgroup", ("cgroup_",)),
    ("nvml", ("nvidia_gpu_",)),
    ("dcgm", ("DCGM_FI_PROF_", "DCGM_FI_DEV_", "DCGM_FI_")),
)


def _catalog() -> dict[str, tuple[str, str]]:
    found: dict[str, tuple[str, str]] = {}
    for spec in CGROUP_METRICS:
        found.setdefault(spec.metric, ("cgroup", spec.key))
    for spec in GPU_METRICS:
        family = spec.family
        header = spec.header.lower()
        short = header[:-1] if header.endswith("%") else spec.key
        found.setdefault(spec.metric, (family, short))
    return found


def catalog() -> dict[str, tuple[str, str]]:
    return _catalog()


def family_of(raw: str) -> str | None:
    for family, prefixes in FAMILY_PREFIXES:
        if any(raw.startswith(prefix) for prefix in prefixes):
            return family
    return None


def catalog_name(raw: str) -> str | None:
    known = catalog().get(raw)
    return "%s-%s" % known if known else None


def name_parts(raw: str) -> tuple[str, str] | None:
    known = catalog().get(raw)
    if known:
        return known
    family = family_of(raw)
    if family is None:
        return None
    for _f, prefixes in FAMILY_PREFIXES:
        for prefix in prefixes:
            if raw.startswith(prefix):
                return family, raw[len(prefix):].lower()
    return None


def _line(out, label: str, text: str) -> None:
    print("%-11s %s" % (label, text), file=out)


def _cont(out, text: str) -> None:
    print("%-11s %s" % ("", text), file=out)


class Unanswered(NamedTuple):
    """What a failed query leaves unknown, which is not the same as absent.

    ``query`` names the query, such as a family's own series query, the GPU discovery that
    the GPU families' queries need, or a label query.
    """

    reason: str
    query: str = "series"

    def because(self) -> str:
        return "the %s query failed (%s)" % (self.query, self.reason)


def _unanswered(exc: Exception, query: str = "series") -> Unanswered:
    first = (str(exc).splitlines() or [type(exc).__name__])[0]
    return Unanswered(_cliutil.redact_credentials(first)[:80], query)


def _count_in(row) -> int:
    """The count one count() sample holds; ValueError when it holds no count, so its query reads
    as unanswered."""
    try:
        value = row["value"][1]
    except (KeyError, IndexError, TypeError):
        value = None
    count = _whole.count(value)
    if count is None:
        raise ValueError("answered %s, which is no count" % repr(value)[:24])
    return count


def _scontrol_config(timeout: float | None) -> dict[str, str]:
    try:
        out = run_capture(["scontrol", "show", "config"], timeout, "scontrol", soft=True)
    except ScopeError:
        return {}
    if not out:
        return {}
    found = {}
    for line in out.splitlines():
        if "=" in line:
            key, _, value = line.partition("=")
            found[key.strip()] = value.strip()
    return found


def check_slurm(out, timeout: float | None) -> dict[str, bool]:
    caps = {"sacct": False, "squeue": False, "acct_cpu": False,
            "gpuutil": False, "gpumem": False, "energy": False}

    for name in ("sacct", "squeue"):
        try:
            answered = run_capture([name, "--version"], timeout, name, soft=True)
        except ScopeError:
            answered = None
        caps[name] = bool(answered)
    present = [n for n in ("sacct", "squeue") if caps[n]]
    missing = [n for n in ("sacct", "squeue") if not caps[n]]
    _line(out, "slurm", ", ".join("%s %s" % (n, OK) for n in present) or "none found")
    if missing:
        _cont(out, "%s: %s not on PATH; %s views unavailable"
              % (FAIL, ", ".join(missing),
                 "running" if "squeue" in missing else "finished"))

    conf = _scontrol_config(timeout)
    if not conf:
        _cont(out, "%s scontrol show config unavailable; accounting capabilities unknown" % WARN)
        return caps

    gather = conf.get("JobAcctGatherType", "")
    caps["acct_cpu"] = bool(gather) and not gather.endswith("/none")
    _cont(out, "%s -> TotalCPU, MaxRSS %s"
          % (gather or "JobAcctGatherType unset", OK if caps["acct_cpu"] else ABSENT))

    tres = conf.get("AccountingStorageTRES", "")
    caps["gpuutil"] = "gres/gpuutil" in tres
    caps["gpumem"] = "gres/gpumem" in tres
    gpu_names = [n for n, on in (("slurm-gpuutil", caps["gpuutil"]),
                                 ("slurm-gpumem", caps["gpumem"])) if on]
    _cont(out, "gres/gpuutil, gres/gpumem %s"
          % ("accounted -> " + ", ".join(gpu_names) if gpu_names
             else "%s; Slurm has no GPU utilization to cross-check against" % ABSENT))

    energy = conf.get("AcctGatherEnergyType", "")
    caps["energy"] = bool(energy) and energy not in ("(null)", "acct_gather_energy/none")
    _cont(out, "AcctGatherEnergyType %s -> slurm-energy %s"
          % (energy or "unset", OK if caps["energy"] else ABSENT))
    return caps


def sample_jobs(timeout: float | None) -> list[tuple[str, str, str]] | None:
    for window in SAMPLE_WINDOWS:
        try:
            found = run_capture(
                ["sacct", "-X", "-a", "-S", window, "-E", "now", "-s", "COMPLETED",
                 "--noheader", "-P", "-o", "JobIDRaw,AllocTRES,AdminComment"],
                timeout, "sacct", soft=True)
        except ScopeError:
            return None
        if found is None:
            return None
        rows = [tuple(ln.split("|", 2)) for ln in found.splitlines() if ln.strip()]
        rows = [r for r in rows if len(r) == 3]
        if rows:
            return rows
    return []


def check_jobstats(out, sample: list[tuple[str, str, str]] | None) -> bool:
    if sample is None:
        _line(out, "jobstats", "%s could not query sacct for AdminComment" % WARN)
        return False
    if not sample:
        _line(out, "jobstats", "%s no finished jobs in the sample window to check" % WARN)
        return False
    summaries = sum(1 for _jid, _tres, comment in sample if comment.startswith("JS1:"))
    if summaries:
        _line(out, "jobstats", "JS1: on %d of %d recent jobs -> offline --cpu view and a "
                           "jobstats cross-check are available" % (summaries, len(sample)))
        return True
    _line(out, "jobstats", "%s no JS1: summaries in AdminComment, so every metric comes from "
                       "Prometheus (no offline view)" % ABSENT)
    return False


def check_config(out, path: str | None) -> None:
    resolved = config.resolve_config_path(path)
    named = _cliutil.redact_value(resolved)
    try:
        if not _cliutil.config_present(resolved, ScopeError):
            _line(out, "config", "%s (not present; built-in defaults in use)" % named)
            return
        cfg = config.load_config(str(resolved))
    except ScopeError as exc:
        _line(out, "config", "%s %s: %s" % (FAIL, named, exc))
        return
    sections = ["[%s]" % name for name in config.read_toml(resolved)]
    if cfg.source_path is None:
        sections = []
    _line(out, "config", "%s  %s" % (named, " ".join(sections) or "(defaults)"))


def _flavor(client, timeout: float | None) -> str:
    """The server's name from its build info, read whole within ``timeout``.

    A failed read raises, so it is not taken for a plain Prometheus.
    """
    data = (client.get_json("/api/v1/status/buildinfo", timeout) or {}).get("data") or {}
    return str(data.get("application") or "Prometheus")


class Retention(NamedTuple):
    """The oldest age, in days, that data answered at, or None; and, when the query for an older
    age failed, what that failure leaves unknown."""

    days: int | None
    unknown: Unanswered | None = None


def probe_retention(client, timeout: float | None) -> Retention:
    now = int(time.time())
    unknown = None
    for days in RETENTION_LADDER_DAYS:
        try:
            if client.query("count(cgroup_cpus)", now - days * 86400, timeout):
                return Retention(days, unknown)
        except Exception as exc:
            unknown = unknown or _unanswered(exc, "%dd retention" % days)
    return Retention(None, unknown)


def _reach(retention: Retention) -> str:
    """How far back data goes, as the probe says it."""
    if retention.days and retention.unknown:
        return ("data found as far back as %dd; older data unknown, because %s"
                % (retention.days, retention.unknown.because()))
    if retention.days:
        return "data found as far back as %dd" % retention.days
    if retention.unknown:
        return "how far back data goes is unknown, because %s" % retention.unknown.because()
    return "data found as far back as %s nothing older than 1d" % WARN


def check_prometheus(out, cfg, timeout: float | None):
    from .prometheus import client_from_config
    try:
        client = client_from_config(cfg, timeout)
    except ScopeError as exc:
        _line(out, "prometheus", "%s %s" % (FAIL, str(exc).splitlines()[0]))
        for line in str(exc).splitlines()[1:]:
            _cont(out, line)
        return None

    shown = config.redact_url(client.url)
    try:
        client.query("up", int(time.time()), timeout)
    except Exception as exc:
        _line(out, "prometheus", "%s %s unreachable: %s"
              % (FAIL, shown, _cliutil.redact_credentials(str(exc))[:80]))
        return None

    try:
        flavor = _flavor(client, timeout)
    except Exception as exc:
        flavor = "server kind unknown, because %s" % _unanswered(exc, "build info").because()
    _line(out, "prometheus", "%s  reachable, %s" % (shown, flavor))
    retention = probe_retention(client, timeout)
    _cont(out, "scrape %ds; %s" % (client.sampling_period, _reach(retention)))
    if retention.days:
        _cont(out, "jobs older than that have no Prometheus metrics; "
                   "they report no-data, not 0%")
    return client


_LABEL_CANDIDATES = {
    "host": ("instance", "host", "node", "nodename"),
    "jobid": ("jobid", "slurm_job_id", "job_id", "job"),
}


def _first_label(client, labels: list[str], metric: str, at,
                 timeout) -> str | Unanswered | None:
    """The first of ``labels`` that ``metric`` series carry, or None when every query answered
    without it.

    Unanswered when a query fails before one is found: a later label is then never put in the
    place of one whose query failed.
    """
    for label in labels:
        try:
            found = client.query("count by (%s) (%s)" % (label, metric), at, timeout)
        except Exception as exc:
            return _unanswered(exc, "%s label" % label)
        if any(s.get("metric", {}).get(label) for s in found):
            return label
    return None


def detect_labels(client, timeout: float | None) -> dict[str, str | Unanswered | None]:
    """Each label field: the configured label, else the first candidate the series carry.

    None when every query answered without one, and Unanswered when a query failed first.
    """
    site = config.get_config().site
    now = int(time.time())
    found: dict[str, str | Unanswered | None] = {}
    for field, configured, kind in (("host_label", site.host_label, "host"),
                                    ("jobid_label", site.jobid_label, "jobid")):
        candidates = [configured] + [c for c in _LABEL_CANDIDATES[kind] if c != configured]
        found[field] = _first_label(client, candidates, "cgroup_cpus", now, timeout)
    join = _first_label(client, ["uuid"], site.gpu_job_join, now, timeout)
    found["gpu_job_join"] = site.gpu_job_join if join == "uuid" else join
    return found


def _tried_cluster_label() -> str:
    return config.get_config().site.cluster_label or config.Site().cluster_label


def detect_cluster_label(client, join: str, timeout: float | None) -> str | None:
    """The cluster label the ``join`` series carry, or "" when they carry none.

    The label tried is ``[site] cluster_label``, or ``slurm_cluster`` when that is empty.
    None when the query fails, so nothing is known.
    """
    label = _tried_cluster_label()
    try:
        found = client.query("count by (%s) (%s)" % (label, join), int(time.time()), timeout)
    except Exception:
        return None
    return label if any(s.get("metric", {}).get(label) for s in found) else ""


def check_labels(out, client, timeout: float | None) -> dict[str, str | None]:
    site = config.get_config().site
    working = detect_labels(client, timeout)
    checks = (("host_label", site.host_label, "node names on cgroup series"),
              ("jobid_label", site.jobid_label, "job join for cgroup series"),
              ("gpu_job_join", "uuid", "GPU join for NVML series"))
    seen: list[str] = []
    for field, shown, _what in checks:
        unknown = working.get(field)
        if isinstance(unknown, Unanswered):
            seen.append("%s unknown: %s" % (shown, unknown.because()))
            continue
        if working.get(field) == (site.gpu_job_join if field == "gpu_job_join"
                                  else getattr(site, field)):
            seen.append("%s %s" % (shown, OK))
            continue
        alt = working.get(field)
        seen.append("%s %s%s" % (shown, ABSENT,
                                 " (this server uses %r; set [site] %s)"
                                 % (alt, field) if alt else ""))
    _line(out, "labels", ";  ".join(seen))
    _cont(out, "(%s)" % ", ".join(what for _f, _s, what in checks))
    _report_coverage(out, client, timeout)
    _report_sources(out)
    return working


_COVERAGE: tuple[tuple[str, str, str], ...] = (
    ("cgroup", "cgroup_cpu_total_seconds", "running CPU%/MEM%"),
    ("nvml", "nvidia_gpu_duty_cycle", "the GPU join, and so every GPU column"),
    ("dcgm", "DCGM_FI_PROF_SM_ACTIVE", "SM_ACT%/TENSOR%/DRAM%"),
)


def host_coverage(client, timeout: float | None) -> dict[str, int | Unanswered]:
    """Per family, how many hosts publish its series, or Unanswered when that is unknown."""
    host_label = config.get_config().site.host_label
    now = int(time.time())
    found: dict[str, int | Unanswered] = {}
    for family, series, _what in _COVERAGE:
        try:
            rows = client.query("count(count by (%s) (%s))" % (host_label, series),
                                now, timeout)
            found[family] = _count_in(rows[0]) if rows else 0
        except Exception as exc:
            found[family] = _unanswered(exc, "%s host count" % series)
    return found


def _report_coverage(out, client, timeout: float | None) -> None:
    counts = host_coverage(client, timeout)
    known = {family: n for family, n in counts.items() if not isinstance(n, Unanswered)}
    widest = max(known.values(), default=0)
    _line(out, "coverage", ";  ".join(
        "%s on %s host(s)" % (family, known.get(family, "?"))
        for family, _series, _what in _COVERAGE))
    for family, _series, what in _COVERAGE:
        unknown = counts.get(family)
        if isinstance(unknown, Unanswered):
            _cont(out, "%s host count unknown, because %s" % (family, unknown.because()))
            continue
        count = known.get(family, 0)
        if widest and count * 10 < widest:
            _cont(out, "%s is thin (%d of %d): %s will read \"-\"%s"
                       % (family, count, widest, what,
                          "; the JS1: summary covers finished jobs"
                          if family == "cgroup" else ""))


def _expand_partitions(spec: str, timeout: float | None) -> list[str]:
    wanted = [t.strip() for t in spec.split(",") if t.strip()]
    if not any(ch in t for t in wanted for ch in "*?["):
        return wanted
    listed = run_capture(["sinfo", "-h", "-o", "%R"], timeout, "sinfo", soft=True)
    known = sorted({line.strip() for line in (listed or "").splitlines() if line.strip()})
    out: list[str] = []
    for token in wanted:
        if not any(ch in token for ch in "*?["):
            out.append(token)
            continue
        hits = fnmatch.filter(known, token)
        if not hits:
            near = [k for k in known if k.startswith(token.split("*")[0][:4])]
            raise ScopeError(
                "no partition matches %r.%s" % (token,
                    " Did you mean: %s?" % ", ".join(near[:8]) if near
                    else " 'sinfo -o %R' lists them."))
        out.extend(hits)
    seen, unique = set(), []
    for name in out:
        if name not in seen:
            seen.add(name)
            unique.append(name)
    return unique


def _partition_nodes(partition: str, timeout: float | None):
    out = run_capture(["sinfo", "-h", "-p", partition, "-o", "%n %T %G"],
                      timeout, "sinfo", soft=True)
    nodes = {}
    for line in (out or "").splitlines():
        parts = line.split(None, 2)
        if len(parts) >= 2:
            gres = parts[2] if len(parts) > 2 else ""
            nodes[parts[0]] = (parts[1], "gpu:" in gres, bool(_MIG_GRES.search(gres)))
    if not nodes:
        raise ScopeError(
            "no nodes in partition %r. 'sinfo -o %%R' lists the partitions." % partition)
    return nodes


_MIG_GRES = re.compile(r"\d+g\.\d+gb")

_MIG_BLIND_COLUMNS = ("GPU%",)


_DOWN_STATES = ("down", "drain", "drng", "fail", "maint", "unk", "boot", "pow",
                "inval", "future", "perfctrs")


_BUSY_STATES = ("alloc", "mix", "comp")


def _strip_state(state: str) -> str:
    return state.rstrip("*$~#+").lower()


def _is_up(state: str) -> bool:
    return not _strip_state(state).startswith(_DOWN_STATES)


def _runs_jobs(state: str) -> bool:
    return _strip_state(state).startswith(_BUSY_STATES)


def _series_hosts(client, series: str, timeout: float | None) -> set[str] | Unanswered:
    """The hosts that publish ``series``, or Unanswered when its query fails."""
    label = config.get_config().site.host_label
    try:
        rows = client.query("count by (%s) (%s)" % (label, series),
                            int(time.time()), timeout)
    except Exception as exc:
        return _unanswered(exc, series)
    return {str(r["metric"].get(label, "?")).split(":")[0] for r in rows}


_SOURCE_ORDER = ("cgroup", "nvml", "dcgm")

_SOURCE_WHAT = {
    "cgroup": "CPU%/MEM%, published per running job",
    "nvml": "duty cycle, memory, and the job-to-GPU join every source depends on",
    "dcgm": "the profiling catalog",
}


def join_owners(client, timeout: float | None):
    """The job ids the join names per host, its series count, and (host, card) for each series
    whose value is no job id; Unanswered when the query fails.

    A host whose cards all report 0, which names no job, is kept with no claim, since it still
    publishes the join.
    """
    try:
        rows = client.query(config.gpu_join(), int(time.time()), timeout)
    except Exception as exc:
        return _unanswered(exc, config.gpu_join())
    owners: dict[str, set] = {}
    malformed: list[tuple[str, str]] = []
    for row in rows:
        try:
            jobid = job_id(row["value"][1])
        except (KeyError, TypeError, IndexError):
            continue
        host = config.short_host(config.host_of(row["metric"]))
        if jobid is None:
            malformed.append((host, str(row["metric"].get("uuid") or host)))
            continue
        claimed = owners.setdefault(host, set())
        if jobid:
            claimed.add(jobid)
    return owners, len(rows), malformed


def running_gpu_hosts(timeout: float | None):
    out = run_capture(["squeue", "-h", "-t", "RUNNING", "-o", "%A|%N|%b"],
                      timeout, "squeue", soft=True)
    if out is None:
        return None
    hosts: dict[str, set] = {}
    live: set = set()
    for line in out.splitlines():
        parts = line.split("|")
        if len(parts) < 3 or not _whole.is_digits(parts[0].strip()):
            continue
        jobid = int(parts[0].strip())
        live.add(jobid)
        if not requested_gpus({"gres": parts[2]}):
            continue
        for host in expand_nodelist(parts[1].strip(), timeout):
            hosts.setdefault(config.short_host(host), set()).add(jobid)
    return hosts, live


def job_ended(jobid: int, timeout: float | None) -> str:
    out = run_capture(["sacct", "-X", "-n", "-P", "-j", str(jobid), "-o", "State,End"],
                      timeout, "sacct", soft=True)
    for line in (out or "").splitlines():
        state, _, end = line.partition("|")
        if state.strip().upper().startswith(UNFINISHED_STATES):
            return ""
        if end.strip() and end.strip() != "Unknown":
            return end.strip()
    return ""


def _classify_claims(owners: dict[str, set], by_host: dict[str, set],
                     live: set) -> tuple[int, int, int]:
    correct = finished = misplaced = 0
    for host, claimed in owners.items():
        for jobid in claimed:
            if jobid in by_host.get(host, ()):
                correct += 1
            elif jobid in live:
                misplaced += 1
            else:
                finished += 1
    return correct, finished, misplaced


def report_label_mapping(out, client, timeout: float | None,
                         scope=None, remaining: bool = False) -> Unanswered | None:
    """Report the second job-to-card mapping on ``scope``'s hosts, or on every host.

    Returns Unanswered when ``[site] gpu_job_label`` names a label and its query fails. When none
    is named, the probe for an unused ``hpc_job`` label is advice, so its failure returns None.
    ``remaining`` says the join named no card, so a label on no host leaves every column blank.
    """
    label = config.gpu_job_label()
    series = config.gpu_job_label_series()
    if label:
        shown = "%s{%s}" % (series[:20], label)
        hosts = _series_hosts(client, '%s{%s!=""}' % (series, label), timeout)
        if isinstance(hosts, Unanswered):
            hosts = hosts._replace(query="%s label" % label)
            _cont(out, "  %-34s %-14s configured ([site] gpu_job_label); unknown, because %s"
                       % (shown, "2nd job join", hosts.because()))
            return hosts
        named = {config.short_host(h) for h in hosts}
        if scope:
            named &= set(scope)
        count = "%d/%d" % (len(named), len(scope)) if scope else str(len(named))
        blank = remaining and not named
        _cont(out, "%s %-34s %-14s %s, configured ([site] gpu_job_label)%s"
                   % (FAIL if blank else " ", shown, "2nd job join", count,
                      "; every GPU column will be blank" if blank else ""))
        return None
    try:
        rows = client.query('count(%s{hpc_job!=""})' % series, int(time.time()), timeout)
        published = _count_in(rows[0]) if rows else 0
    except Exception as exc:
        _cont(out, "  %-34s %-14s unknown, because %s"
                   % ("%s{hpc_job}" % series[:20], "2nd job join",
                      _unanswered(exc, "hpc_job label").because()))
        return None
    if published:
        _cont(out, "%s %d series carry an 'hpc_job' label that sgpu scope is not using;"
                   % (WARN, published))
        _cont(out, "    set [site] gpu_job_label = \"hpc_job\" for a second job-to-card "
                   "mapping,")
        _cont(out, "    which answers for jobs the %s join misses" % config.gpu_join())
    else:
        _cont(out, "  %-34s %-14s none; %s is the single point of failure"
                   % ("(no second mapping)", "2nd job join", config.gpu_join()))
    return None


def check_gpu_join(out, client, timeout: float | None, scope=None,
                   full: bool = False) -> list[tuple[str, Unanswered]]:
    """Report the job-to-card mappings on ``scope``'s hosts, or on every host.

    Returns each mapping whose query failed, by its row name: the join, and the job label when
    ``[site] gpu_job_label`` names one. Coverage is incomplete while either is unanswered.
    """
    sample = join_owners(client, timeout)
    join = config.gpu_join()
    label = config.gpu_job_label()
    remaining = "the %s label is the remaining job-to-card mapping" % label if label else ""
    unanswered: list[tuple[str, Unanswered]] = []
    owners: dict[str, set] = {}
    if isinstance(sample, Unanswered):
        _cont(out, "%s %-34s could not be queried; %s"
                   % (FAIL, join[:33], remaining or "no job resolves to a card without it"))
        unanswered.append(("job->card join", sample))
    else:
        owners, rows, malformed = sample
        if scope:
            owners = {h: js for h, js in owners.items() if h in scope}
            malformed = [(h, card) for h, card in malformed if h in scope]
        if owners:
            count = "%d/%d" % (len(owners), len(scope)) if scope else str(len(owners))
            _cont(out, "  %-34s %-14s %s" % (join[:33], "job->card join", count))
        else:
            _cont(out, "%s %-34s %s; %s"
                       % (FAIL, join[:33],
                          "%d series, none carrying a job id" % rows if rows
                          else "no series at all",
                          remaining or "every GPU column will be blank"))
        _report_malformed(out, malformed)
    unknown = report_label_mapping(out, client, timeout, scope, remaining=not owners)
    if unknown is not None:
        unanswered.append(("2nd job join", unknown))
    if owners:
        _check_join_values(out, owners, timeout, full)
    return unanswered


def _check_join_values(out, owners: dict[str, set], timeout: float | None, full: bool) -> None:
    """Check the jobs the join names against the GPU jobs squeue says are running."""
    sampled = running_gpu_hosts(timeout)
    if sampled is None:
        _cont(out, "%s squeue unavailable, so the mapping's values were not checked; "
                   "presence is not freshness" % WARN)
        return
    by_host, live = sampled

    judged = {h: js for h, js in by_host.items() if h in owners and js}
    if not judged:
        _cont(out, "  no GPU job running on these hosts, so the mapping has nothing to "
                   "be checked against")
        return
    blind = sorted(h for h, js in judged.items() if not (js & owners[h]))
    partial = sorted(h for h, js in judged.items()
                     if (js & owners[h]) and (js - owners[h]))
    newest_claimed = max((j for js in owners.values() for j in js), default=0)
    newest_running = max((j for js in judged.values() for j in js), default=0)

    if not blind and not partial:
        _cont(out, "  every host running a GPU job is named by one of its own cards")
        if not full:
            _cont(out, "  --full splits the claims by kind, including any stale ones on "
                       "idle cards")
            return
    else:
        _cont(out, "%s %d of %d host(s) running a GPU job: their cards name none of it"
                   % (FAIL if blind else WARN, len(blind), len(judged)))
        if partial:
            _cont(out, "  %d more name some of their jobs but not all" % len(partial))
        if newest_claimed and newest_running > newest_claimed:
            ended = job_ended(newest_claimed, timeout)
            _cont(out, "  newest job id any card claims is %d%s,"
                       % (newest_claimed, ", which ended %s" % ended if ended else ""))
            _cont(out, "    but %d is running; the mapping %s"
                       % (newest_running,
                          "stopped taking new jobs then" if ended else "looks frozen"))
        label = config.gpu_job_label()
        _cont(out, "  jobs newer than that %s"
                   % ("reach their cards only through the %s label; see its row above" % label
                      if label else "report blank GPU columns; sgpu scope has no other "
                                    "job-to-card mapping"))
        if not full:
            _cont(out, "  --full lists the affected hosts and splits the claims by kind")
            return
    correct, finished, misplaced = _classify_claims(owners, by_host, live)
    total = correct + finished + misplaced
    if total:
        _cont(out, "  %d claim(s): %d%% correct, %d%% name a finished job, %d%% name a "
                   "job on another host"
                   % (total, round(100 * correct / total), round(100 * finished / total),
                      round(100 * misplaced / total)))
        if finished or misplaced:
            _cont(out, "  mostly %s"
                       % ("a mapping that never clears: cards still name jobs that "
                          "ended" if finished >= misplaced else
                          "mis-attribution: cards name live jobs that run elsewhere"))
    for host in blind + partial:
        stale = sorted(owners[host] - by_host.get(host, set()))
        _cont(out, "    %-22s runs %s;  cards claim %s"
                   % (host, " ".join(str(j) for j in sorted(judged[host])),
                      " ".join(str(j) for j in stale) or "(nothing)"))


def _report_malformed(out, malformed: list[tuple[str, str]]) -> None:
    if malformed:
        _cont(out, "%s %d series name no valid Slurm job id, such as %s; their cards count "
                   "for no job" % (WARN, len(malformed), malformed[0][1]))


def _coverage_series():
    from . import cpu, dcgm
    host, gpu = cpu.catalog(), dcgm.catalog()
    columns = {spec.column for spec in gpu.default_specs}
    by_family: dict[str, list[tuple[str, str, bool]]] = {}

    def winner(resolution, column: str) -> str:
        for spec in resolution.specs:
            if spec.column == column:
                return spec.family
        return ""

    for spec in host.candidates:
        if spec.column in ("CPU%", "MEM%") and spec.metric:
            by_family.setdefault(spec.family, []).append(
                (spec.metric, spec.column,
                 winner(host.resolved, spec.column) == spec.family))
    for spec in gpu.metrics:
        if spec.column in columns and spec.metric:
            by_family.setdefault(spec.family, []).append(
                (spec.metric, spec.column,
                 winner(gpu.resolved, spec.column) == spec.family))
    return by_family


def _column_order(columns) -> list[str]:
    from . import cpu, dcgm
    order = ([s.column for s in cpu.catalog().resolved.specs]
             + [s.column for s in dcgm.catalog().all_specs])
    rank = {c: i for i, c in enumerate(order)}
    return sorted(columns, key=lambda c: rank.get(c, len(rank)))


def report_column_coverage(out, client, timeout: float | None,
                           partition: str = "", full: bool = False) -> int:
    from . import dcgm
    by_family = _coverage_series()
    names = _expand_partitions(partition, timeout) if partition else []
    nodes = _partition_nodes(",".join(names), timeout) if names else {}
    states = {n: st for n, (st, _g, _m) in nodes.items()}
    up = {n for n, (st, _g, _m) in nodes.items() if _is_up(st)}
    gpu_up = {n for n in up if nodes[n][1]}
    mig = {n for n in up if nodes[n][2]}
    skipped = len(nodes) - len(up)

    if partition:
        _line(out, "coverage", "%d partition(s): %s" % (len(names), ", ".join(names)))
        _cont(out, "%d of %d node(s) up%s"
                   % (len(up), len(nodes),
                      " (%d down/drained, not counted)" % skipped if skipped else ""))
    else:
        _line(out, "coverage", "cluster-wide (name a partition to see which nodes are "
                               "missing)")

    absent_by_node: dict[str, list[str]] = {}
    unanswered: list[tuple[str, Unanswered]] = []
    families: dict[str, str] = {}
    for family in _SOURCE_ORDER:
        rows = by_family.get(family)
        if not rows:
            continue
        print("", file=out)
        _line(out, family, _SOURCE_WHAT.get(family, ""))
        for series, column, serving in rows:
            hosts = _series_hosts(client, series, timeout)
            mark = "*" if serving else " "
            if isinstance(hosts, Unanswered):
                _cont(out, "%s %-34s %-14s query failed" % (mark, series[:33], column))
                if serving:
                    unanswered.append((column, hosts))
                continue
            if partition:
                scope = up if family == "cgroup" else gpu_up
                count = ("%d/%d" % (len(hosts & scope), len(scope)) if scope
                         else "-  (no GPU nodes)")
                if serving:
                    for node in sorted(scope - hosts):
                        absent_by_node.setdefault(node, []).append(column)
                        families[column] = family
            else:
                count = str(len(hosts))
            _cont(out, "%s %-34s %-14s %s" % (mark, series[:33], column, count))
        if family == "nvml":
            unanswered += check_gpu_join(out, client, timeout, gpu_up if partition else None,
                                         full=full)

    print("", file=out)
    _cont(out, "* serving that column now. Unmarked rows are what another --gpu-source "
               "would read.")
    stored = sorted(dcgm.catalog().resolved.from_jobstats)
    if stored:
        _cont(out, "jobstats also serves %s for a finished job, stored per job in "
                   "sacct," % ", ".join(stored))
        _cont(out, "  so it has no host coverage; the rows above are what a running job "
                   "falls back to.")
    if not partition:
        _cont(out, "  sgpu scope probe --coverage PARTITION")
        return _report_unanswered(out, unanswered)

    if not (absent_by_node or unanswered):
        _cont(out, "every serving series covers every node that is up")
        return 0

    faults: dict[str, list[str]] = {}
    expected: dict[str, tuple[str, set, set]] = {}

    def note_expected(key: str, explanation: str, column: str, node: str) -> None:
        _text, cols, hosts = expected.setdefault(key, (explanation, set(), set()))
        cols.add(column)
        hosts.add(node)

    for node in sorted(absent_by_node):
        state = states.get(node, "?")
        for column in absent_by_node[node]:
            family = families[column]
            if family == "cgroup" and not _runs_jobs(state):
                note_expected(
                    "nojob",
                    "no job is running, and cgroup series exist per running job rather "
                    "than per node", column, node)
            elif node in mig and column in _MIG_BLIND_COLUMNS:
                note_expected(
                    "mig",
                    "MIG partitions the card, so there is no whole device for either "
                    "exporter to report a duty cycle on", column, node)
            else:
                faults.setdefault(node, []).append(column)

    print("", file=out)
    if faults:
        _line(out, "missing", "%d node(s) with an unexplained gap:" % len(faults))
        for node in sorted(faults):
            cols = faults[node]
            fams = sorted({families[c] for c in cols})
            _cont(out, "%-16s %-11s no %s: %s"
                       % (node, "(%s)" % states.get(node, "?"), "/".join(fams),
                          ", ".join(cols)))
    else:
        _line(out, "missing", "nothing unexplained%s"
                              % (" among the series that answered" if unanswered else ""))

    for i, key in enumerate(sorted(expected)):
        explanation, cols, hosts = expected[key]
        if i == 0:
            print("", file=out)
        label = "expected" if i == 0 else ""
        header = ("%d node(s) have no %s: %s."
                  % (len(hosts), "/".join(_column_order(cols)), explanation))
        for j, line in enumerate(textwrap.wrap(header, 92)):
            (_line(out, label, line) if j == 0 and label else _cont(out, line))
        for line in textwrap.wrap(", ".join(sorted(hosts)), 88):
            _cont(out, "  " + line)
    return _report_unanswered(out, unanswered)


def _report_unanswered(out, unanswered: list[tuple[str, Unanswered]]) -> int:
    """Name each required series whose query failed: a serving one, the join or a configured job
    label. 1 when one did, since coverage is then unknown, else 0."""
    if not unanswered:
        return 0
    print("", file=out)
    _line(out, "unknown", "coverage is incomplete: %d required series did not answer"
                          % len(unanswered))
    for column, why in unanswered:
        _cont(out, "%-14s %s" % (column, why.because()))
    _cont(out, "run the probe again once Prometheus answers")
    return 1


def _report_sources(out) -> None:
    from . import config as config_module
    from . import dcgm
    resolution = dcgm.catalog().resolved
    _line(out, "sources", "preference %s" % ", ".join(resolution.preference))
    for name, columns in resolution.by_source():
        shown = list(columns)[:6]
        _cont(out, "%-5s serves %s%s" % (name, " ".join(shown),
                                         " ..." if len(columns) > len(shown) else ""))
    label = config_module.gpu_job_label()
    if label:
        _cont(out, "the job-to-card mappings are the %s join and the %s label on %s; every"
                   " GPU column needs one of them whatever the preference"
                   % (config_module.gpu_join(), label, config_module.gpu_job_label_series()))
    else:
        _cont(out, "the %s join is required whatever the preference: it is the only"
                   " job-to-card mapping" % config_module.gpu_join())


def detect_scrape(client, timeout: float | None) -> int | None:
    now = int(time.time())
    for metric in ("nvidia_gpu_duty_cycle", "cgroup_cpus", "up"):
        try:
            found = client.query("%s[10m]" % metric, now, timeout)
        except Exception:
            continue
        gaps: Counter = Counter()
        for series in found[:50]:
            stamps = [int(v[0]) for v in series.get("values", [])]
            gaps.update(b - a for a, b in zip(stamps, stamps[1:]))
        if gaps:
            return gaps.most_common(1)[0][0]
    return None


_IDLE_MARGIN = 1.15


def measure_power_floors(client, timeout: float | None,
                         window: str = "1h") -> dict[str, tuple[int | None, str]]:
    """A power floor per GPU model, with the evidence for it.

    A failed query raises rather than counting as a model without samples, so a floor is never
    worked out from one of the two quantiles alone.
    """
    now = int(time.time())

    def quantile(q: float, busy: str) -> dict[str, float]:
        expr = ("quantile by (modelName) (%s, avg_over_time("
                "(DCGM_FI_DEV_POWER_USAGE and on(UUID) DCGM_FI_PROF_SM_ACTIVE %s)[%s:5m]))"
                % (q, busy, window))
        found = client.query(expr, now, timeout)
        out = {}
        for series in found:
            model = series.get("metric", {}).get("modelName", "")
            try:
                watts = _whole.sample(series["value"][1])
            except (KeyError, IndexError, TypeError):
                continue
            if model and watts is not None:
                out[model] = watts
        return out

    idle, busy = quantile(0.9, "== 0"), quantile(0.1, "> 0")
    floors: dict[str, tuple[int | None, str]] = {}
    for model in sorted(set(idle) | set(busy)):
        lo, hi = idle.get(model), busy.get(model)
        if lo is None:
            floors[model] = (None, "no idle samples in the last %s" % window)
        elif hi is None:
            floors[model] = (int(round(lo * _IDLE_MARGIN / 10.0) * 10),
                             "idle p90 %.0f W; no busy samples, so %+d%% above idle"
                             % (lo, round((_IDLE_MARGIN - 1) * 100)))
        elif hi <= lo:
            floors[model] = (None, "idle p90 %.0f W and busy p10 %.0f W overlap; "
                                   "measure again over a longer window" % (lo, hi))
        else:
            floors[model] = (int(round((lo + hi) / 2 / 10.0) * 10),
                             "idle p90 %.0f W, busy p10 %.0f W" % (lo, hi))
    return floors


_PROBE_TRIES = 5


def _gpu_job_candidates(sample: list[tuple[str, str, str]] | None) -> list[str]:
    single, multi = [], []
    for jobid, tres, _comment in sample or ():
        if "gres/gpu=" not in tres or not _whole.is_digits(jobid):
            continue
        (single if "gres/gpu=1," in tres + "," else multi).append(jobid)
    return single + multi


def _names_for(client, selector: str, at, timeout) -> dict[str, int]:
    """Each series name ``selector`` matches, with how many series carry it."""
    found = client.query("count by (__name__) (%s)" % selector, at, timeout)
    return {s["metric"].get("__name__", "?"): _count_in(s) for s in found}


def _samples_for(client, selector: str, at, timeout) -> dict[str, tuple[str, int]]:
    found = client.query(selector, at, timeout)
    out: dict[str, tuple[str, int]] = {}
    for row in found:
        name = row["metric"].get("__name__", "?")
        try:
            value = str(row["value"][1])
        except (KeyError, IndexError, TypeError):
            continue
        if name in out:
            out[name] = (out[name][0], out[name][1] + 1)
        else:
            out[name] = (value, 1)
    return out


def _answered(families) -> list[tuple[str, dict]]:
    return [(family, found) for family, found in families if not isinstance(found, Unanswered)]


def probe_series(client, jobid: str | None, timeout: float | None,
                 sample=None, samples: bool = False):
    """The job probed and, per family, the series it carries, or Unanswered when a query it
    needs failed; None when no job could be probed.

    When no card is found and a GPU discovery failed, the GPU families are Unanswered rather
    than left out, since the server may carry them.
    """
    from .dcgm import DiscoveryFailed, discover_gpus
    from .slurm import CONFIGURED_HINTS, fetch, hints_for

    wanted = [jobid] if jobid else _gpu_job_candidates(sample)[:_PROBE_TRIES]
    if not wanted:
        return None
    record = gpus = None
    lost: Unanswered | None = None
    for candidate in wanted:
        with hints_for(CONFIGURED_HINTS):
            records = fetch([candidate], timeout)
        found = records.get(candidate) or next(iter(records.values()), None)
        if found is None:
            if jobid:
                raise ScopeError("no such job: %s" % jobid)
            continue
        record = found
        try:
            gpus = discover_gpus(found, client, timeout, strict=True)
        except DiscoveryFailed as exc:
            gpus, lost = [], _unanswered(exc, "GPU discovery")
        if gpus or jobid:
            break
    if record is None:
        return None

    site = config.get_config().site
    selectors = [("cgroup", "{%s=\"%s\"}" % (site.jobid_label, record.jobid_raw))]
    if gpus:
        uuids = "|".join(g["uuid"] for g in gpus)
        selectors.append(("nvml", '{uuid=~"%s"}' % uuids))
        selectors.append(("dcgm", '{UUID=~"%s"}' % uuids))

    families: list[tuple[str, dict | Unanswered]] = []
    read = _samples_for if samples else _names_for
    for family, selector in selectors:
        try:
            found = read(client, selector, record.end, timeout)
        except Exception as exc:
            families.append((family, _unanswered(exc)))
            continue
        families.append((family, {name: value for name, value in found.items()
                                  if family_of(name) == family}))
    if lost is not None and not gpus:
        families += [("nvml", lost), ("dcgm", lost)]
    return record, families


def _sampled(entry) -> str:
    if not isinstance(entry, tuple):
        return ""
    value, count = entry
    return value if count == 1 else "%s  (first of %d)" % (value, count)


def discover_metrics(out, client, jobid: str | None, timeout: float | None,
                     sample: list[tuple[str, str, str]] | None = None,
                     full: bool = False) -> int:
    probed = probe_series(client, jobid, timeout, sample, samples=full)
    if probed is None:
        print("\nno recently finished GPU job to probe with; name one:"
              "\n  sgpu scope probe --metrics JOBID", file=out)
        return 1
    record, families = probed

    print(file=out)
    print("metrics carried for job %s (%s, %d GPU(s), ran %s)"
          % (record.jobid, record.state, record.gpus, record.runtime), file=out)
    if record.gpus and len(families) == 1:
        print("  (no GPUs discovered: CPU-only job, or no samples in its window)",
              file=out)

    catalogued_by_family: dict[str, list[str]] = {}
    for raw, (family, _short) in catalog().items():
        catalogued_by_family.setdefault(family, []).append(raw)

    for family, found in families:
        if isinstance(found, Unanswered):
            print("\n%s: unknown, because %s; run the probe again" % (family, found.because()),
                  file=out)
            continue
        known = catalogued_by_family.get(family, [])
        missing = [raw for raw in known if raw not in found]
        print("\n%s: %d cataloged, %d present, %d not in sgpu scope's catalog"
              % (family, len(known), len(known) - len(missing),
                 sum(1 for raw in found if raw not in catalog())), file=out)
        rows = ([(catalog_name(raw) or NEW, raw, _sampled(found[raw]))
                 for raw in sorted(found)]
                + [(catalog_name(raw) or NEW, raw, "%s here" % ABSENT)
                   for raw in sorted(missing)])
        name_w = max((len(name) for name, _r, _s in rows), default=1)
        raw_w = max((len(raw) for _n, raw, _s in rows), default=1)
        for name, raw, status in rows:
            print("  %-*s  %-*s  %s" % (name_w, name, raw_w, raw, status), file=out)

    _print_config_guide(out)
    return 0


def _print_config_guide(out) -> None:
    target = config.resolve_config_path()
    print("""
Mapping this to %s

The left column is a metric's sgpu scope name. A config file may drop the family
prefix, since the names are unique across families: dcgm-sm_act is written
sm_act. For example, the metrics that the summary, the series and --all-metrics
collect:

  [metrics]
  summary = ["gpu", "sm_act", "tensor", "power"]
  timeseries = ["gpu", "sm_act", "power"]
  extended = "all"

A row marked "%s" is a series your server exports that sgpu scope has no name for.
'sgpu scope probe --toml' writes a [metrics.FAMILY.NAME] table for each one, ready
to append. A table with a built-in name changes only the keys it writes.

A row marked "%s" is in sgpu scope's catalog but your server does not carry it,
usually because of the hardware (DFMA%% exists on H100 and not on A100). Nothing to do; the
column stays blank.

docs/configuration.md in the sgpu source describes every key, and 'sgpu scope config'
shows how each value resolved.""" % (target, NEW, ABSENT), file=out)


def run(out, cfg, config_path: str | None, timeout: float | None,
        metrics: bool = False, toml: bool = False,
        jobid: str | None = None, init: bool = False, full: bool = False,
        coverage: str | None = None) -> int:
    notes = sys.stderr if (toml or init) else out
    check_slurm(notes, timeout)
    sample = sample_jobs(timeout)
    check_jobstats(notes, sample)
    check_config(notes, config_path)
    client = check_prometheus(notes, cfg, timeout)
    if client is None:
        print("\nThe Slurm sections above are unaffected; only the metric views need "
              "an endpoint.", file=notes)
        return 1
    check_labels(notes, client, timeout)
    if init:
        return write_config(out, notes, client, cfg, config_path, timeout, jobid, sample)
    if toml:
        return emit_toml(out, client, jobid, timeout, sample, notes=notes)
    if metrics:
        return discover_metrics(out, client, jobid, timeout, sample, full=full)
    if coverage is not None:
        print("", file=out)
        return report_column_coverage(out, client, timeout, coverage, full=full)
    print("\nNext:\n"
          "  sgpu scope probe --init       write a config for this site from the above\n"
          "  sgpu scope probe --metrics    what this server carries, and its config names\n"
          "  sgpu scope probe --toml       the same as an editable [metrics] block\n"
          "  sgpu scope probe --coverage   per-column host coverage, and what is missing",
          file=out)
    return 0


def write_config(out, notes, client, cfg, config_path: str | None,
                 timeout: float | None, jobid: str | None, sample) -> int:
    import io as _io

    buffer = _io.StringIO()
    emit_config(buffer, client, cfg, timeout, jobid, sample, notes=notes)
    text = buffer.getvalue()

    path = config_path or str(config.init_target_path())
    refused = _load_problem(text)
    if refused:
        print("\nnot writing %s, because the configuration generated for it does not load: "
              "%s\nHere it is instead." % (path, refused), file=notes)
        out.write(text)
        return 1
    if os.path.exists(path):
        print("\nnote: %s already exists, so this is stdout rather than a write.\n"
              "      Compare it, or redirect if you mean to replace it." % path,
              file=notes)
        out.write(text)
        return 0
    directory = os.path.dirname(path)
    try:
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, "w") as fh:
            fh.write(text)
    except OSError as exc:
        print("\ncannot write %s: %s; here it is instead." % (path, exc), file=notes)
        out.write(text)
        return 1
    print("\nwrote %s (%d lines)\n\n"
          "Next, what it resolves to:\n"
          "  sgpu scope config\n"
          "Try it on a recent job:\n"
          "  sgpu scope -j JOBID\n"
          "Every other setting, at its built-in default:\n"
          "  sgpu scope config --example"
          % (path, len(text.splitlines())), file=notes)
    return 0


def _load_problem(text: str) -> str:
    """Why the configuration loader refuses ``text``, or "" when it loads.

    The text is read on its own, as the file it would become, without the caller's environment.
    """
    import tempfile

    try:
        with tempfile.TemporaryDirectory(prefix="sgpu-init-") as directory:
            path = os.path.join(directory, "scope.toml")
            with open(path, "w") as fh:
                fh.write(text)
            config.load_config(path, env={})
    except (ScopeError, ValueError) as exc:
        return str(exc)
    except OSError as exc:
        return "it could not be checked (%s)" % exc
    return ""


def _present_series(client, jobid: str | None, timeout: float | None,
                    sample=None) -> tuple[set | None, dict[str, Unanswered]]:
    """The series the probed job carries, or None when no job could be probed, and each family
    that a failed query leaves unknown."""
    probed = probe_series(client, jobid, timeout, sample)
    if probed is None:
        return None, {}
    _record, families = probed
    unanswered = {family: found for family, found in families if isinstance(found, Unanswered)}
    return {name for _family, names in _answered(families) for name in names}, unanswered


def _nvml_preference(present: set | None,
                     unknown: Collection[str] = ()) -> tuple[str, ...] | None:
    """``[gpu] source`` for a server that carries NVML series and no DCGM series, else None.

    NVML moves ahead of DCGM and jobstats keeps its place, so GPU% and POWER_W come from NVML.
    Families in ``unknown`` were not measured, so a DCGM family there is never taken as absent.
    """
    families = {family_of(name) for name in present or ()}
    if "nvml" not in families or "dcgm" in families or "dcgm" in unknown:
        return None
    return source.parse_preference(("jobstats", "nvml"))


def _default_views(preference: tuple[str, ...]) -> config.Metrics:
    """The built-in views as a configuration with ``[gpu] source`` set to ``preference`` has them."""
    from . import dcgm
    before = dcgm.catalog().preference
    dcgm.set_preference(preference)
    try:
        return config.Metrics()
    finally:
        dcgm.set_preference(before)


def _view_metrics(specs, present: set | None,
                  unknown: Collection[str] = ()) -> tuple[list[str], list[str]]:
    """The view's metrics kept and dropped by the series the probed job carries.

    A metric of a family in ``unknown`` is kept, since whether the server carries it is not known.
    """
    if present is None:
        return [_config_name(s) for s in specs], []
    carried = [s.metric in present or s.family in unknown for s in specs]
    return ([_config_name(s) for s, keep in zip(specs, carried) if keep],
            [_config_name(s) for s, keep in zip(specs, carried) if not keep])


def _config_name(spec) -> str:
    from . import cpu
    if cpu.spec_named(spec.key) is not None:
        return spec.header.lower()
    return spec.key


def _toml_str(value: str) -> str:
    return '"%s"' % value.replace("\\", "\\\\").replace('"', '\\"')


def _write_tables(out, tables: list[tuple[str, list[str]]]) -> None:
    """Each table that has settings, separated by a blank line; an empty one is left out."""
    out.write("\n\n".join("[%s]\n%s" % (name, "\n".join(lines))
                          for name, lines in tables if lines) + "\n")


def emit_config(out, client, cfg, timeout: float | None,
                jobid: str | None = None, sample=None, notes=None) -> None:
    """Detected settings as TOML on ``out``; what was not detected, as plain lines on ``notes``."""
    notes = sys.stderr if notes is None else notes
    cluster = ""
    try:
        cluster = _scontrol_config(timeout).get("ClusterName", "")
    except Exception:
        pass
    print("\ninit: detected values for %s only; docs/scope/admin.md in the sgpu source says "
          "how each one is measured" % (cluster or "this cluster"), file=notes)

    scrape = detect_scrape(client, timeout)
    prometheus = ["sampling_period = %d" % scrape] if scrape else []
    if not scrape:
        print("  [prometheus] sampling_period: not measured, so the built-in %d applies"
              % client.sampling_period, file=notes)

    labels = detect_labels(client, timeout)
    site = []
    for field, what in (("host_label", "node names on cgroup series"),
                        ("jobid_label", "the job join for cgroup series"),
                        ("gpu_job_join", "the only job-to-GPU join there is")):
        value = labels.get(field)
        if isinstance(value, Unanswered):
            print("  [site] %s: not measured, because %s, so it is left out rather than "
                  "replaced by another label; run 'sgpu scope probe --init' again to measure it"
                  % (field, value.because()), file=notes)
        elif value:
            site.append("%-12s = %s" % (field, _toml_str(value)))
        else:
            print("  [site] %s: nothing answered, so it is left out; %s is missing here, "
                  "and sgpu scope cannot guess the equivalent series" % (field, what),
                  file=notes)
    found_join = labels.get("gpu_job_join")
    join = found_join if isinstance(found_join, str) else None
    tried = _tried_cluster_label()
    cluster_label = detect_cluster_label(client, join, timeout) if join else None
    if cluster_label is None:
        print("  [site] cluster_label: not measured, because %s, so it is left out"
              % ("the query for a %s label on %s failed" % (tried, join) if join
                 else "the job-to-GPU join was not measured"
                 if isinstance(found_join, Unanswered)
                 else "the job-to-GPU join did not answer"), file=notes)
    else:
        site.append("%-12s = %s" % ("cluster_label", _toml_str(cluster_label)))
    if cluster_label == "":
        print("  [site] cluster_label = \"\": the %s series carry no %s label, so finding a "
              "finished job's GPUs puts no cluster filter on them; if one Prometheus serves "
              "several clusters, name the label that carries the Slurm cluster instead"
              % (join, tried), file=notes)

    present, unanswered = _present_series(client, jobid, timeout, sample)
    if present is None:
        print("  [metrics]: not narrowed, because no recently finished GPU job could be "
              "probed; 'sgpu scope probe --init --metrics JOBID' narrows it to that job",
              file=notes)
    for family, unknown in sorted(unanswered.items()):
        print("  [metrics] %s: not measured, because %s, so nothing below is inferred from it "
              "and no %s metric is dropped; run 'sgpu scope probe --init' again to measure it"
              % (family, unknown.because(), family), file=notes)
    unknown_gpu = sorted({"dcgm", "nvml"} & set(unanswered))
    if unknown_gpu:
        print("  [gpu] source: not measured, because nothing is known of the %s series, so it "
              "is left out and the built-in order applies" % " and ".join(unknown_gpu),
              file=notes)
    preference = _nvml_preference(present, unanswered)
    views = config.get_config().metrics if preference is None else _default_views(preference)
    gpu = []
    if preference is not None:
        listed = "[%s]" % ", ".join(_toml_str(name) for name in preference)
        gpu.append("source = %s" % listed)
        print("  [gpu] source = %s: this server carries NVML series and no DCGM series, so "
              "GPU%% and POWER_W come from NVML and [metrics] names NVML metrics" % listed,
              file=notes)
    metrics = []
    for view in ("summary", "timeseries"):
        kept, dropped = _view_metrics(getattr(views, view), present, unanswered)
        if not kept:
            print("  [metrics] %s: left out, because this server carries none of %s, so the "
                  "built-in list applies; 'sgpu scope probe --metrics' lists what it carries"
                  % (view, ", ".join(dropped)), file=notes)
            continue
        metrics.append("%-10s = [%s]" % (view, ", ".join(_toml_str(k) for k in kept)))
        if dropped:
            print("  [metrics] %s: dropped %s, which this server does not carry"
                  % (view, ", ".join(dropped)), file=notes)

    power = ["default = %g" % config.DEFAULT_POWER_W]
    try:
        floors = measure_power_floors(client, timeout)
    except Exception as exc:
        floors = {}
        print("  [eff.floor.power]: no per-model floor, because %s; run 'sgpu scope probe "
              "--init' again to measure it" % _unanswered(exc, "power").because(), file=notes)
    else:
        if not floors:
            print("  [eff.floor.power]: no per-model floor, because the DCGM power or "
                  "SM-activity series were not found", file=notes)
    for model, (value, why) in sorted(floors.items()):
        if value is None:
            print("  [eff.floor.power] %s: left out, %s" % (_toml_str(model), why),
                  file=notes)
        else:
            power.append("%s = %d" % (_toml_str(model), value))
            print("  [eff.floor.power] %s = %d: %s" % (_toml_str(model), value, why),
                  file=notes)

    _write_tables(out, [("prometheus", prometheus), ("site", site), ("gpu", gpu),
                        ("metrics", metrics), ("eff.floor.power", power)])


_STRUCTURAL = {
    "cgroup_cpus": "denominator for the CPU percentages",
    "cgroup_memory_total_bytes": "denominator for the memory percentages",
    "cgroup_uid": "identity, not a measurement",
    "nvidia_gpu_jobId": "the job-to-GPU join; see [site] gpu_job_join",
    "nvidia_gpu_jobUid": "identity, not a measurement",
}


def _cgroup_fields(raw: str) -> tuple[str, str] | None:
    if raw.endswith("_seconds"):
        return "rate", "cpus"
    if raw.endswith("_bytes"):
        return "gauge", "total_memory"
    return None


def _gpu_scale(raw: str) -> tuple[float, bool]:
    """The scale for an exporter series, and whether it is a guess the operator must check."""
    if "_PROF_" in raw and raw.endswith(("_ACTIVE", "_OCCUPANCY")):
        return 100, False
    if raw.endswith("_UTIL"):
        return 1, False
    return 1, True


def emit_toml(out, client, jobid: str | None, timeout: float | None,
              sample=None, notes=None) -> int:
    """A table on ``out`` for each series sgpu scope has no name for; the rest on ``notes``."""
    notes = sys.stderr if notes is None else notes
    probed = probe_series(client, jobid, timeout, sample)
    if probed is None:
        print("toml: no recently finished GPU job to probe with; name one:\n"
              "  sgpu scope probe --toml JOBID", file=notes)
        return 1
    record, families = probed
    print("\ntoml: probed job %s (%s, %d GPU(s)). Standard output holds a table for each "
          "series sgpu scope has no name for, to append to %s; docs/configuration.md in "
          "the sgpu source describes each key"
          % (record.jobid, record.state, record.gpus, config.resolve_config_path()),
          file=notes)

    tables = []
    for family, found in families:
        if isinstance(found, Unanswered):
            print("  %s: not written, because %s; run it again" % (family, found.because()),
                  file=notes)
            continue
        named = []
        for raw in sorted(found):
            if raw in _STRUCTURAL:
                print("  %s: not a metric (%s), so not written" % (raw, _STRUCTURAL[raw]),
                      file=notes)
            elif raw in catalog():
                named.append(catalog_name(raw))
            else:
                table = _metric_table(notes, family, raw)
                if table:
                    tables.append(table)
        if named:
            print("  %s: already named, so not written: %s" % (family, ", ".join(named)),
                  file=notes)
    if tables:
        out.write("\n\n".join(tables) + "\n")
    elif len(_answered(families)) < len(families):
        print("  nothing to write from the families that answered", file=notes)
    else:
        print("  nothing to write: sgpu scope already names every series this job carries",
              file=notes)
    print("  slurm-* and jobstats-* columns come from sacct, so no table defines one; "
          "docs/scope/admin.md lists them", file=notes)
    return 0


def _metric_table(notes, family: str, raw: str) -> str | None:
    """The table that names ``raw``, or None, with the reason on ``notes``."""
    parts = name_parts(raw)
    if parts is None:
        return None
    _f, short = parts
    lines = ['[metrics.%s.%s]' % (family, short), 'query  = "%s"' % raw]
    if family == "cgroup":
        shape = _cgroup_fields(raw)
        if shape is None:
            print("  %s: not written; sgpu scope divides every cgroup metric by an "
                  "allocation (cpus or total_memory), and a count has none" % raw,
                  file=notes)
            return None
        kind, denom = shape
        lines.append('header = "%s%%"' % short.upper())
        lines.append('kind   = "%s"' % kind)
        lines.append('denom  = "%s"' % denom)
    else:
        scale, guessed = _gpu_scale(raw)
        percent = scale == 100 or raw.endswith("_UTIL")
        lines.append('header = "%s%s"' % (short.upper(), "%" if percent else ""))
        lines.append('scale  = %g' % scale)
        if guessed:
            print("  %s: scale = 1 is a guess; check its raw units, and set scale if it is "
                  "a fraction or bytes" % raw, file=notes)
    return "\n".join(lines)
