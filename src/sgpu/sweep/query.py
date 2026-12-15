import contextlib
import csv
import dataclasses
import datetime
import itertools
import json
import math
import operator
import os
import re
import sqlite3
import sys
import time
from collections.abc import Callable, Iterator, Sequence

from sgpu import _cliutil, _epoch

from . import records, requeues, settings
from .decision import EMAIL, metric_pairs, start_of
from .settings import needs_nolock
from .vocabulary import (
    CPU_WASTEFUL,
    DECIDED,
    DONE,
    MAYBE_SENT,
    NO_SECOND_SOURCE,
    NOTIFIABLE,
    QUALIFIER,
    WARNINGS,
    WASTEFUL,
)


def _default_db() -> str:
    return settings.layout().db


def connect(path: str) -> sqlite3.Connection:
    if not os.path.exists(path):
        raise SystemExit("no store at %s (pass --db)" % path)
    return sqlite3.connect(_cliutil.sqlite_uri(path, read_only=True, nolock=needs_nolock(path)),
                           uri=True)


ID_COLUMNS = frozenset(("run_id", "run"))

_DISPLAY_ZONE = None


def set_display_zone(zone) -> None:
    global _DISPLAY_ZONE
    _DISPLAY_ZONE = zone


def show(rows: Sequence[Sequence], headers: Sequence[str], as_csv: bool,
         note: str = "", ids_only: bool = False) -> None:
    if ids_only:
        print_jobids(rows, headers)
        return
    if as_csv:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(headers)
        writer.writerows(rows)
        return
    if not rows:
        print("  (nothing)")
        return
    keep = [h in ID_COLUMNS for h in headers]
    cells = [[("" if c is None else str(c) if keep[i]
               else records.in_zone(str(c), _DISPLAY_ZONE))
              for i, c in enumerate(row)] for row in rows]
    widths = [max(len(headers[i]), max(len(r[i]) for r in cells))
              for i in range(len(headers))]
    numeric = [all(_is_number(r[i]) for r in cells) for i in range(len(headers))]
    def line(values):
        return "  ".join(v.rjust(widths[i]) if numeric[i] else v.ljust(widths[i])
                         for i, v in enumerate(values)).rstrip()
    print("  " + line(headers))
    print("  " + "-" * (sum(widths) + 2 * (len(widths) - 1)))
    for row in cells:
        print("  " + line(row))
    if note:
        print("\n  %s" % note)


def print_jobids(rows: Sequence[Sequence], headers: Sequence[str]) -> None:
    index = list(headers).index("jobid")
    for jobid in dict.fromkeys(str(row[index]) for row in rows):
        print(jobid)


def newest_jobs(rows, headers, limit):
    index = headers.index("job_start")
    job = headers.index("jobid")
    starts = {}
    for row in rows:
        starts.setdefault(str(row[job]), set()).add(row[index])
    kept = [row for row in rows if row[index] == max(starts[str(row[job])])]
    if limit >= 0:
        kept = kept[:limit]
    others = {}
    for row in kept:
        jobid = str(row[job])
        older = sorted(starts[jobid] - {row[index]}, reverse=True)
        if older:
            others[jobid] = (row[index], older)
    return ([list(row[:index]) + list(row[index + 1:]) for row in kept],
            list(headers[:index]) + list(headers[index + 1:]), others)


def _start_text(start):
    return datetime.datetime.fromtimestamp(start, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def note_other_jobs(others, command="job"):
    for jobid, (kept, starts) in others.items():
        known = [_shown(_start_text(start)) for start in starts if start]
        description = "started " + ", ".join(known) if known else ""
        if 0 in starts:
            description += (", " if description else "") + "start unknown"
        count = len(starts)
        print("note: job ID %s also names %d %s job%s (%s); see %s with"
              % (jobid, count, "older" if all(start < kept for start in starts) else "other",
                 "s" if count > 1 else "", description, "them" if count > 1 else "it"),
              file=sys.stderr)
        for start in starts:
            value = _start_text(start) if start else "0"
            print(("  sgpu sweep query actions --job %s --start %s" if command == "actions"
                   else "  sgpu sweep query job %s --start %s") % (jobid, value), file=sys.stderr)


def start_bound(text):
    if text == "0":
        return 0
    bound = _epoch.utc_bound(text)
    if bound is not None:
        return bound
    raise settings.ConfigError(
        "--start takes 0, a UTC instant (e.g. 2026-03-04T15:00:00Z) or a date "
        "(e.g. 2026-03-04); got %s" % _cliutil.shown(text))


def _pick_start(jobid, starts, text):
    if not text:
        return max(starts)
    bound = start_bound(text)
    eligible = [start for start in starts if start <= bound and (start or text == "0")]
    if eligible:
        return max(eligible)
    raise settings.ConfigError(
        "job ID %s has no job started at or before %s; --start takes one of: %s"
        % (jobid, _start_text(bound),
           ", ".join(_start_text(start) if start else "0" for start in sorted(starts, reverse=True))))


SINCE_AGE = re.compile(r"\d+[smhd]", re.ASCII)

SINCE_INSTANT = re.compile(r"\d{4}-\d\d-\d\d(T\d\d:\d\d(:\d\d)?Z?)?", re.ASCII)

SINCE_FORMS = ("an age, a whole number with s, m, h or d (e.g. 24h, 7d), or a UTC instant "
               "(e.g. 2026-11-01 or 2026-11-01T09:00:00Z)")


def since_instant(text: str, name: str = "--since") -> str:
    """The UTC instant ``text`` names: an age back from now, or the instant as given.

    "" stays "", for no bound. Anything else, such as ``2w`` or ``1h30m``, is refused: compared
    with the stored timestamps as text it would match nothing or everything.
    """
    text = (text or "").strip()
    if not text or SINCE_INSTANT.fullmatch(text):
        return text
    if not SINCE_AGE.fullmatch(text):
        raise settings.ConfigError("%s takes %s; got %s"
                                   % (name, SINCE_FORMS, _cliutil.shown(text)))
    from sgpu.scope.config import parse_duration
    from sgpu.scope.errors import ScopeError
    try:
        age = parse_duration(text)
    except ScopeError as exc:
        raise settings.ConfigError("%s: %s" % (name, exc))
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - age))


def until_instant(text: str, name: str = "-E/--endtime") -> str:
    """The exclusive UTC end ``text`` names: a date ends with its day, an instant is left out."""
    text = (text or "").strip()
    if not text:
        return ""
    if not SINCE_INSTANT.fullmatch(text):
        return since_instant(text, name)
    try:
        if len(text) == 10:
            day = datetime.date.fromisoformat(text) + datetime.timedelta(days=1)
            return day.isoformat() + "T00:00:00Z"
        instant = datetime.datetime.fromisoformat(text.removesuffix("Z"))
        return instant.strftime("%Y-%m-%dT%H:%M:%SZ")
    except (ValueError, OverflowError):
        raise settings.ConfigError("%s takes %s; got %s"
                                   % (name, SINCE_FORMS, _cliutil.shown(text)))


def window(args) -> tuple[str, str]:
    since = since_instant(args.since)
    until = until_instant(args.until)
    if since and until:
        try:
            start = datetime.datetime.fromisoformat(since.removesuffix("Z"))
        except ValueError:
            raise settings.ConfigError("--since takes %s; got %s"
                                       % (SINCE_FORMS, _cliutil.shown(args.since)))
        if datetime.datetime.fromisoformat(until.removesuffix("Z")) <= start:
            raise settings.ConfigError(
                "-E/--endtime %s is not after -S/--since %s, so the window holds nothing"
                % (args.until, args.since))
    return since, until


def bounded(where: str, values: list, column: str, since: str, until: str) -> str:
    if since:
        where += " AND %s >= ?" % column
        values.append(since)
    if until:
        where += " AND %s < ?" % column
        values.append(until)
    return where


def _shown(run: str) -> str:
    return records.in_zone(run, _DISPLAY_ZONE)


def _is_number(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


def query(db, sql: str, args: Sequence = ()) -> tuple[list, list[str]]:
    cursor = db.execute(sql, args)
    return cursor.fetchall(), [d[0] for d in cursor.description]


def filters(*wanted) -> tuple[str, list]:
    clauses, values = [], []
    for column, value in wanted:
        if value:
            clauses.append(" AND %s = ?" % column)
            values.append(value)
    return "".join(clauses), values


@contextlib.contextmanager
def narrow(db, args, table: str = "job_observations", prefix: str = "o.",
           runs: Sequence[str] | None = None) -> Iterator[tuple[str, str, list]]:
    """The join, the condition and the values that select what ``args`` name in ``table``, for
    the statements of a block: the runs and job ids it names are matched through
    :func:`_picked` until the block ends."""
    with contextlib.ExitStack() as picks:
        where, values = "", []
        join, run_where, run_values = picks.enter_context(run_clause(
            db, list(runs) if runs is not None else commas(args.run), table, prefix))
        where += run_where
        values += run_values

        clause, held = whoever(list(args.terms or []), prefix,
                               NAME_COLUMNS[table])
        where += clause
        values += held

        jobs = commas(args.job)
        if jobs:
            where += " AND %sjobid IN (%s)" % (prefix, picks.enter_context(_picked(db, jobs)))

        columns = NAME_COLUMNS[table]
        precise = [("%s%s" % (prefix, column), getattr(args, column, ""))
                   for column in ("partition", "user") if column in columns]
        clause, held = filters(*precise)
        where += clause
        where = bounded(where, held, prefix + TIME_COLUMNS[table], *window(args))
        values += held

        if args.confirmed and table == "job_observations":
            where += " AND %squalified = 1" % prefix
        yield join, where, values


def _english(words: Sequence[str]) -> str:
    words = list(words)
    if len(words) < 2:
        return "".join(words)
    return "%s or %s" % (", ".join(words[:-1]), words[-1])


FORGOTTEN_FLAGS = ("run", "job", "since", "start", "starttime", "endtime", "jobids", "status",
                   "action", "partition", "user", "min", "metric", "full", "limit",
                   "csv", "confirmed", "by-user", "class", "classes")


def row_class(row: dict) -> str:
    """The first word of WARNINGS whose flag is true in ``row``, else ""."""
    return next((word for word in WARNINGS if row.get(QUALIFIER[word])), "")


def wanted_classes(text: str) -> list[str]:
    words = [word.strip() for word in (text or "").split(",") if word.strip()]
    unknown = [word for word in words if word not in WARNINGS]
    if unknown:
        raise settings.ConfigError("--class takes %s, separated by commas; got %s"
                                   % (_english(WARNINGS), _cliutil.shown(", ".join(unknown))))
    return list(dict.fromkeys(words))


def _flag(db, word: str, alias: str = "o.", aggregate: bool = False) -> str:
    column = QUALIFIER[word]
    if not _has(db, "job_observations", column):
        return "0"
    return "MAX(%s%s)" % (alias, column) if aggregate else "%s%s" % (alias, column)


def class_sql(db, alias: str = "o.", aggregate: bool = False) -> str:
    """The SQL for :func:`row_class` of a row, or of a group with ``aggregate``."""
    return "CASE %s ELSE '' END" % " ".join(
        "WHEN %s = 1 THEN '%s'" % (_flag(db, word, alias, aggregate), word) for word in WARNINGS)


def class_clause(db, args, alias: str = "o.") -> str:
    words = wanted_classes(getattr(args, "classes", ""))
    if not words:
        return ""
    return " AND (%s) IN (%s)" % (class_sql(db, alias), ", ".join("'%s'" % w for w in words))


def confirmed_clause(db: sqlite3.Connection, args: "QueryArgs", alias: str = "o.") -> str:
    words = wanted_classes(args.classes)
    if not words:
        return "%squalified = 1" % alias
    return "(%s) IN (%s)" % (class_sql(db, alias), ", ".join("'%s'" % word for word in words))


def _suggest(term: str) -> str:
    if term.lower() in FORGOTTEN_FLAGS:
        return "; did you mean --%s?" % term.lower()
    if re.fullmatch(r"\d{4}-\d\d-\d\d", term, re.ASCII):
        return "; did you mean `-S %s -E %s` (that day), or `--run %s` (its runs)?" % (
            term, term, term)
    if re.match(r"^\d+(-\d+)?$", term, re.ASCII):
        return "; did you mean `--run %s`, or `--job %s`?" % (term, term)
    if "T" in term and ":" in term:
        return "; did you mean `--run %s`?" % term
    return ""


def warn_unmatched(db, args, table: str = "job_observations", label: str = "query") -> None:
    terms = list(args.terms or [])
    for term in unmatched(db, terms, table) if terms else []:
        print("  %s: %r names no %s in the store%s"
              % (label, term, _english(NAME_COLUMNS[table]), _suggest(term)),
              file=sys.stderr)


METRIC_ORDER = ("GPU%", "SM_ACT%", "TENSOR%", "MEM%", "DRAM%", "CPU%", "POWER_W")


def metric_names(db) -> list[str]:
    found = [row[0] for row in query(
        db, "SELECT DISTINCT metric FROM observation_sweep_metrics")[0]]
    preferred = [name for name in METRIC_ORDER if name in found]
    return preferred + sorted(set(found) - set(preferred))


def _quoted(name: str) -> str:
    return '"%s"' % name.replace('"', '""')


def metric_means(db, args, members: str, values: list,
                 order: str) -> tuple[list, list[str]]:
    """The jobs ``members`` selects, each with its mean of every metric over all its runs.

    ``members`` is a query with one row per job and at least jobid, user and partition; it
    alone decides which jobs are shown, and ``order``, over its columns as ``j``, their order.
    """
    names = metric_names(db)
    args._metrics_found = bool(names)
    columns = ["j.jobid", "j.user", "j.partition", "j.job_start"]
    columns += ["ROUND(AVG(CASE WHEN m.metric = ? THEN m.mean END), 2) AS %s" % _quoted(name)
                for name in names]
    columns.append("COUNT(DISTINCT m.run_id) AS runs")
    rows, headers = query(db, """
        SELECT %s
        FROM (%s) j
        LEFT JOIN (
            observation_sweep_metrics m JOIN job_observations x
            ON x.run_id = m.run_id AND x.partition = m.partition AND x.jobid = m.jobid
        ) ON m.jobid = j.jobid AND %s = j.job_start
        GROUP BY j.jobid, j.job_start
        ORDER BY %s""" % (", ".join(columns), members, _start(db, "x."), order),
        list(names) + values)
    return newest_jobs(rows, headers, args.limit)


def job_rows(db, args, runs: Sequence[str] | None = None,
             health: bool = False) -> tuple[list, list[str]]:
    with narrow(db, args, runs=runs) as (join, where, values):
        return _job_rows(db, args, join, where, values, health)


def _health_verdict(db) -> tuple[str, str]:
    """The select item and the joins that give a job's health: its partition and its round."""
    joins, flags = "", []
    for table, alias, partition in (
            ("sweep_health", "hs", " AND hs.partition = o.partition"),
            ("round_health", "hr", "")):
        if _has(db, table, "healthy"):
            joins += "\n        LEFT JOIN %s %s ON %s.run_id = o.run_id%s" % (table, alias, alias, partition)
            flags.append(alias + ".healthy")
        else:
            flags.append("NULL")
    refused = " OR ".join("%s = 0" % flag for flag in flags)
    judged = " AND ".join("%s = 1" % flag for flag in flags)
    return (" CASE WHEN %s THEN 'NO' WHEN %s THEN 'yes' ELSE '?' END AS health"
            % (refused, judged), joins)


def _job_rows(db, args, join: str, where: str, values: list,
              health: bool = False) -> tuple[list, list[str]]:
    where += class_clause(db, args)
    start = _start(db)

    if args.metric:
        return metric_means(db, args, """
            SELECT o.jobid, %s AS job_start, MAX(o.user) AS user, MAX(o.partition) AS partition
            FROM job_observations o%s
            WHERE 1=1%s
            GROUP BY o.jobid, %s""" % (start, join, where, start), values, "j.partition, j.jobid")

    if args.actions or args.pending:
        where += (" AND (COALESCE(k.status, '') <> 'done'"
                  " OR COALESCE(e.status, '') <> 'done')"
                  if args.pending else "")
        rows, headers = query(db, """
            SELECT o.jobid, %s AS job_start, MAX(o.user) AS user, MAX(o.partition) AS partition,
                   CASE MAX(o.qualified) WHEN 1 THEN 'yes' ELSE 'no' END AS confirmed,
                   COALESCE(MAX(k.status), '-') AS killed,
                   COALESCE(MAX(e.status), '-') AS emailed
            FROM job_observations o%s
            LEFT JOIN job_actions k
                   ON k.jobid = o.jobid AND k.action = 'kill' AND %s
            LEFT JOIN job_actions e
                   ON %s AND e.action = 'email' AND %s
            WHERE 1=1%s
            GROUP BY o.jobid, %s, o.user
            ORDER BY MAX(o.partition), o.jobid""" % (start, join, _same_run(db, "k", "o", "job_observations"),
                          _same_id(db, "e", "o", "job_observations"),
                          _same_job(db, "e", "o", "job_observations"), where, start), values)
        return newest_jobs(rows, headers, args.limit)

    confirmed = " CASE o.qualified WHEN 1 THEN 'yes' ELSE 'no' END AS confirmed"
    if args.min:
        select = "o.run_id, o.jobid, o.user, o.partition, o.verdict," + confirmed
    elif args.full:
        select = ("o.partition, o.jobid, o.name, o.user, o.account, o.verdict," + confirmed)
    else:
        select = "o.partition, o.jobid, o.user, o.account, o.verdict," + confirmed
    if not args.min:
        select += ", %s AS class" % class_sql(db)
    if (args.full or args.csv) and not args.min:
        select += ", %s AS idle_gpus" % _idle_gpus(db)
    if health:
        verdict, joined = _health_verdict(db)
        select += "," + verdict
        join += joined
    rows, headers = query(db, """
        SELECT %s, %s AS job_start
        FROM job_observations o%s
        WHERE 1=1%s
        ORDER BY o.partition, o.qualified DESC, o.jobid""" % (select, start, join, where), values)
    return newest_jobs(rows, headers, args.limit)


def _footer(*parts) -> str:
    return "\n  ".join(part for part in parts if part)


def tally(rows: Sequence[Sequence], headers: Sequence[str]) -> str:
    if not rows:
        return ""
    index = {name: position for position, name in enumerate(headers)}
    if not {"confirmed", "killed", "emailed"} <= set(index):
        return ""

    def count(column, *wanted):
        return sum(1 for row in rows if str(row[index[column]]) in wanted)

    parts = ["%d confirmed" % count("confirmed", "yes"),
             "%d killed" % count("killed", DONE),
             "%d notices delivered" % count("emailed", DONE)]
    undecided = count("killed", "-")
    if undecided:
        parts.append("%d never decided" % undecided)
    stuck = count("emailed", "skipped", "failed")
    if stuck:
        parts.append("%d with nobody to tell" % stuck)
    return ", ".join(parts) + " (of %d job(s))" % len(rows)


def columns_note(args, table: str = "job_observations") -> str:
    lines = []
    terms = list(args.terms or [])
    if terms:
        lines.append("matched against %s: %s"
                     % (_english(NAME_COLUMNS[table]), ", ".join(terms)))
    if args.actions or args.pending:
        lines.append("killed/emailed are each job's standing NOW, not what the selected run"
                     " did:\n  a decision row is per job run and is rewritten when that run is"
                     " decided again.\n  `-` means none was ever recorded. `sgpu sweep query"
                     " actions --job <id>` has the detail.")
        if args.pending:
            lines.append("--pending: anything not carried out. While rounds are dry that is"
                         " everything,\n  which is the answer; nothing has happened yet.")
    elif args.metric:
        lines.append("each metric is the mean over every run of that job, not only the runs"
                     " selected; `runs` is how many observations it rests on.")
        if not getattr(args, "_metrics_found", True):
            lines.append("this store holds no metrics; nothing has been loaded that carried"
                         " them, so there is nothing to average.")
    elif args.min:
        lines.append("--min drops name and account; drop it for those, --metric for the means.")
    return "\n  ".join(lines)


def cmd_offenders(db, args) -> None:
    since, until = window(args)
    if args.run:
        _choose_runs(db, args, "job_observations", "offenders")
    warn_unmatched(db, args, label="offenders")
    note = "strikes = confirmed sweeps, not hours. At a 120m cadence 3 strikes is ~7h."
    if since:
        note += "\n  counted within --since %s, i.e. at or after %s" % (args.since, since)
        note += " and before %s." % until if until else "."
    elif until:
        note += "\n  counted before %s, from -E %s." % (until, args.until)
    with narrow(db, args) as (join, where, values):
        start = _start(db)
        confirmed = confirmed_clause(db, args)
        idle_column = ""
        source = "job_observations o%s" % join
        if (args.full or args.csv) and not (args.metric or args.min):
            source = """(
                SELECT o.*, %s AS idle_gpus,
                       ROW_NUMBER() OVER (
                           PARTITION BY o.jobid, %s
                           ORDER BY o.observed_at DESC, o.run_id DESC, o.partition
                       ) AS idle_rank
                FROM job_observations o%s WHERE %s%s
            ) o""" % (_idle_gpus(db), start, join, confirmed, where)
            where = ""
            idle_column = ", MAX(CASE WHEN o.idle_rank = 1 THEN o.idle_gpus END) AS idle_gpus"
        offenders = """
            SELECT o.jobid, %s AS job_start,
                   MAX(o.user)        AS user,
                   MAX(o.account)     AS account,
                   MAX(o.partition)   AS partition,
                   %s                 AS class,
                   COUNT(*)           AS strikes,
                   MIN(o.observed_at) AS first_seen,
                   MAX(o.observed_at) AS last_seen%s
            FROM %s
            WHERE %s%s
            GROUP BY o.jobid, %s
            HAVING COUNT(*) >= ?""" % (
                start, class_sql(db, aggregate=True), idle_column, source, confirmed, where, start)
        values.append(args.min_strikes)
        if args.metric:
            rows, headers, others = metric_means(db, args, offenders, values,
                                         "j.strikes DESC, j.last_seen DESC, j.jobid")
        else:
            rows, headers = query(db, """
                SELECT * FROM (%s)
                ORDER BY strikes DESC, last_seen DESC, jobid""" % offenders, values)
            rows, headers, others = newest_jobs(rows, headers, args.limit)
    if args.metric:
        show(rows, headers, args.csv, _footer(columns_note(args), note))
        note_other_jobs(others)
        return
    show(rows, headers, args.csv, note, ids_only=args.jobids)
    note_other_jobs(others)


NAME_COLUMNS = {
    "job_observations": ("partition", "user", "account"),
    "job_actions": ("partition", "user"),
    "sweep_health": ("partition",),
}

TIME_COLUMNS = {
    "job_observations": "observed_at",
    "job_actions": "decided_at",
    "sweep_health": "swept_at",
}


def whoever(terms: Sequence[str], prefix: str = "o.",
            columns: Sequence[str] = ("partition", "user", "account")) -> tuple[str, list]:
    if not terms:
        return "", []
    clauses, values = [], []
    for term in terms:
        clauses.append("(%s)" % " OR ".join("%s%s = ?" % (prefix, column)
                                            for column in columns))
        values += [term] * len(columns)
    return " AND (%s)" % " OR ".join(clauses), values


def unmatched(db, terms: Sequence[str], table: str = "job_observations") -> list[str]:
    columns = NAME_COLUMNS[table]
    where = " OR ".join("%s = ?" % column for column in columns)
    missing = []
    for term in terms:
        rows, _ = query(db, "SELECT 1 FROM %s WHERE %s LIMIT 1" % (table, where),
                        [term] * len(columns))
        if not rows:
            missing.append(term)
    return missing


LATEST = "latest"


def commas(values: Sequence[str] | None) -> list[str]:
    return [part.strip() for value in (values or []) for part in str(value).split(",")
            if part.strip()]


def known_runs(db, table: str = "") -> list[str]:
    runs = [row[0] for row in query(
        db, "SELECT DISTINCT run_id FROM sweep_runs ORDER BY run_id DESC")[0]]
    if table in NAME_COLUMNS:
        runs += [row[0] for row in query(
            db, "SELECT DISTINCT run_id FROM %s WHERE run_id != '' ORDER BY run_id DESC"
                % table)[0]]
    return sorted(dict.fromkeys(run for run in runs if run), reverse=True)


def resolve_runs(db, selectors: Sequence[str],
                 table: str = "") -> tuple[list[str], list[str]]:
    if not selectors:
        return [], []
    if [s.lower() for s in selectors] == [LATEST]:
        return [LATEST], []
    return pick_runs(known_runs(db, table), selectors)


def _choose_runs(db, args, table: str, label: str) -> None:
    """Resolve the ``--run`` given in ``args`` in place, saying which selectors match no run.

    A selection that matches no run at all is refused: left empty, it would stand for every run.
    """
    given = ",".join(commas(args.run))
    args.run, complaints = resolve_runs(db, commas(args.run), table)
    for complaint in complaints:
        print("  %s: %s" % (label, complaint), file=sys.stderr)
    if not args.run:
        raise _matched_none(label, "--run %r" % given)


def _matched_none(label: str, given: str) -> settings.ConfigError:
    return settings.ConfigError(
        "%s: %s matches no run in this store, so nothing was answered. "
        "`sgpu sweep query hist` lists the runs." % (label, given))


_PICKED = itertools.count(1)


@contextlib.contextmanager
def _picked(db, values: Sequence[str]) -> Iterator[str]:
    """A query of ``values`` for an ``IN (...)``, for the statements of a block.

    The values go into a TEMP table of their own, one bound value a row, so that no statement
    binds more than _MAX_VARIABLES values, the most an SQLite build before 3.32 takes, however
    many runs or job ids are named, and none of them is written into SQL. A store opened
    read-only still writes the TEMP tables of its connection, which are apart from its file.
    The table is dropped when the block ends, and the transaction that filling it began is
    ended then too, unless the connection was in one before, so a reader keeps no lock on the
    store.
    """
    name = "temp.sgpu_picked_%d" % next(_PICKED)
    began = db.in_transaction
    db.execute("CREATE TABLE %s (value TEXT NOT NULL)" % name)
    try:
        db.executemany("INSERT INTO %s (value) VALUES (?)" % name,
                       [(str(value),) for value in values])
        yield "SELECT value FROM %s" % name
    finally:
        db.execute("DROP TABLE %s" % name)
        if not began:
            db.commit()


@contextlib.contextmanager
def run_clause(db, runs: Sequence[str], table: str = "job_observations",
               prefix: str = "o.") -> Iterator[tuple[str, str, list]]:
    """The join, the condition and the values that keep ``table`` to ``runs``, for the
    statements of a block: ``[LATEST]`` is each partition's newest run, and named runs are
    matched through :func:`_picked`."""
    if not runs:
        yield "", "", []
    elif list(runs) == [LATEST]:
        yield ("""
        JOIN (SELECT partition, MAX(run_id) AS run_id
              FROM %s GROUP BY partition) newest
          ON %spartition = newest.partition AND %srun_id = newest.run_id""" % (
            table, prefix, prefix), "", [])
    else:
        with _picked(db, runs) as chosen:
            yield "", " AND %srun_id IN (%s)" % (prefix, chosen), []


def cmd_latest(db, args) -> None:
    if not args.run:
        args.run = [LATEST]
    else:
        _choose_runs(db, args, "", "latest")
    warn_unmatched(db, args, label="latest")
    rows, headers, others = job_rows(db, args)
    show(rows, headers, args.csv, _footer(tally(rows, headers), columns_note(args)),
         ids_only=args.jobids)
    note_other_jobs(others)


def cmd_job(db, args) -> None:
    start = _start(db)
    starts = [row[0] for row in db.execute(
        "SELECT DISTINCT %s FROM job_observations o WHERE o.jobid = ?" % start, (args.jobid,))]
    chosen = _pick_start(args.jobid, starts, args.start) if starts else 0
    gpu = ("o.gpu_verdict, CASE o.gpu_qualified WHEN 1 THEN 'yes' ELSE 'no' END AS gpu_confirmed,"
           if _has(db, "job_observations", "gpu_qualified")
           else "'' AS gpu_verdict, 'no' AS gpu_confirmed,")
    rows, headers = query(db, """
        SELECT o.observed_at, o.partition,
               CASE WHEN r.verdict_window IS NULL OR r.verdict_window = ''
                    THEN '?' ELSE r.verdict_window END AS window,
               o.label, o.verdict, o.withheld,
               CASE o.qualified WHEN 1 THEN 'yes' ELSE 'no' END AS confirmed,
               %s %s AS class, %s AS idle_gpus, %s AS idle_rule, %s AS idle_units, o.summary
        FROM job_observations o
        LEFT JOIN sweep_runs r
               ON r.run_id = o.run_id AND r.partition = o.partition
        WHERE o.jobid = ? AND %s = ? ORDER BY o.observed_at""" % (
            gpu, class_sql(db), _idle_gpus(db), _idle_rule(db, "job_observations", "o"),
            "o.idle_units" if _has(db, "job_observations", "idle_units") else "''", start),
        (args.jobid, chosen))
    show(rows, headers, args.csv)
    if rows and not args.csv:
        metrics, mheaders = query(db, """
            SELECT m.metric, ROUND(AVG(m.mean), 2) AS mean_over_runs
            FROM observation_sweep_metrics m JOIN job_observations o
              ON o.run_id = m.run_id AND o.partition = m.partition AND o.jobid = m.jobid
            WHERE o.jobid = ? AND %s = ?
            GROUP BY m.metric ORDER BY m.metric""" % start, (args.jobid, chosen))
        print()
        show(metrics, mheaders, False)
    other = sorted(set(starts) - {chosen}, reverse=True)
    if other:
        note_other_jobs({args.jobid: (chosen, other)})


@contextlib.contextmanager
def _scoped(db, args, label: str) -> Iterator[tuple[str, str, list]]:
    if args.run:
        _choose_runs(db, args, "job_observations", label)
    warn_unmatched(db, args, label=label)
    with narrow(db, args) as scoped:
        yield scoped


def scope_note(args) -> str:
    said = []
    for flag, label in (("run", "run"), ("job", "job"), ("terms", "name"),
                        ("partition", "partition"), ("user", "user"), ("since", "since"),
                        ("until", "until")):
        value = getattr(args, flag, None)
        if value:
            words = value if isinstance(value, (list, tuple)) else [value]
            said.append("%s %s" % (label, ", ".join(str(word) for word in words)))
    return "scoped to: %s" % "; ".join(said) if said else ""


def _scoped_jobids(db, join: str, where: str, values: list,
                   limit: int) -> tuple[list, list[str]]:
    return query(db, """
        SELECT o.jobid FROM job_observations o%s
        WHERE 1=1%s
        GROUP BY o.jobid ORDER BY MAX(o.observed_at) DESC, o.jobid
        LIMIT ?""" % (join, where), values + [limit])


def cmd_users(db, args) -> None:
    with _scoped(db, args, "users") as (join, where, values):
        confirmed = confirmed_clause(db, args)
        if args.jobids:
            print_jobids(*_scoped_jobids(db, join, " AND " + confirmed + where, values,
                                         args.limit))
            return
        rows, headers = query(db, """
            SELECT o.user, o.account, COUNT(*) AS confirmed_obs,
                   COUNT(DISTINCT o.jobid || '@' || %s) AS jobs, MAX(o.observed_at) AS last_seen
            FROM job_observations o%s
            WHERE %s%s
            GROUP BY o.user, o.account ORDER BY confirmed_obs DESC LIMIT ?"""
            % (_start(db), join, confirmed, where), values + [args.limit])
    show(rows, headers, args.csv, scope_note(args))


def cmd_partitions(db, args) -> None:
    if args.class_counts:
        for flag, given in (("--class", args.classes), ("--job", commas(args.job)),
                            ("--user", getattr(args, "user", ""))):
            if given:
                raise settings.ConfigError(
                    "--classes prints the count of each class, so it takes no %s" % flag)
        if args.run:
            _choose_runs(db, args, "sweep_health", "partitions")
        warn_unmatched(db, args, "sweep_health", "partitions")
        counts = (
            ("cpu-good", "cpu_good_jobs"), ("cpu-bad", "cpu_bad_jobs"),
            ("cpu-wasteful", "cpu_qualified_jobs"), ("gpu-good", "gpu_good_jobs"),
            ("gpu-bad", "gpu_bad_jobs"), ("gpu-wasteful", "gpu_qualified_jobs"),
            ("good", "good_jobs"), ("bad", "bad_jobs"), ("wasteful", "qualified_jobs"),
        )
        columns = ", ".join(
            '%s AS "%s"' % (
                "COALESCE(h.%s, '-')" % column if _has(db, "sweep_health", column) else "'-'", name)
            for name, column in counts)
        with narrow(db, args, "sweep_health", "h.") as (join, where, values):
            rows, headers = query(db, """
                SELECT partition, swept_at, %s FROM (
                    SELECT h.*, ROW_NUMBER() OVER (
                        PARTITION BY h.partition ORDER BY h.swept_at DESC, h.run_id DESC
                    ) AS class_rank
                    FROM sweep_health h%s WHERE 1=1%s
                ) h WHERE h.class_rank = 1 ORDER BY h.partition""" % (columns, join, where), values)
        show(rows, headers, args.csv,
             "counts of the newest round of each partition in scope; "
             "- means the round did not record that count")
        return
    with _scoped(db, args, "partitions") as (join, where, values):
        if args.jobids:
            where += class_clause(db, args)
            print_jobids(*_scoped_jobids(db, join, where, values, args.limit))
            return
        confirmed = ("SUM(CASE WHEN %s THEN 1 ELSE 0 END)" % confirmed_clause(db, args)
                     if args.classes else "SUM(o.qualified)")
        rows, headers = query(db, """
            SELECT o.partition,
                   COUNT(*) AS observations,
                   %s AS confirmed,
                   COUNT(DISTINCT o.jobid || '@' || %s) AS jobs,
                   COUNT(DISTINCT o.run_id) AS sweeps
            FROM job_observations o%s
            WHERE 1=1%s
            GROUP BY o.partition ORDER BY confirmed DESC""" % (confirmed, _start(db), join, where), values)
    show(rows, headers, args.csv, scope_note(args))


def _in_effect(known: Sequence[str], selector: str) -> str:
    if not re.match(r"^\d{4}-\d\d-\d\dT", selector, re.ASCII):
        return ""
    earlier = [run for run in known if run <= selector]
    if not earlier:
        return ""
    return ("\n  the run in effect then was %s. (A decision is stamped when it was made,"
            "\n  which is after the sweep that justified it.)" % earlier[0])


def pick_runs(known: Sequence[str], selectors: Sequence[str]) -> tuple[list[str], list[str]]:
    chosen, complaints = [], []
    for selector in selectors:
        if re.match(r"^\d+$", selector, re.ASCII):
            index = int(selector)
            if 1 <= index <= len(known):
                chosen.append(known[index - 1])
            else:
                complaints.append("%s: there %s only %d run%s"
                                  % (selector, "is" if len(known) == 1 else "are",
                                     len(known), "" if len(known) == 1 else "s"))
        elif re.match(r"^\d+-\d+$", selector, re.ASCII):
            start, end = (int(part) for part in selector.split("-"))
            span = [known[i - 1] for i in range(start, end + 1) if 1 <= i <= len(known)]
            if span:
                chosen += span
            else:
                complaints.append("%s: outside the %d run%s there are (a run_id needs its"
                                  " full timestamp; --since takes a date)"
                                  % (selector, len(known), "" if len(known) == 1 else "s"))
        else:
            matched = [run for run in known
                       if run == selector or run.startswith(selector)
                       or _shown(run) == selector or _shown(run).startswith(selector)]
            if matched:
                chosen += matched
            else:
                complaints.append("%s: no run_id matches%s"
                                  % (selector, _in_effect(known, selector)))
    return list(dict.fromkeys(chosen)), complaints


def cmd_hist(db, args) -> None:
    selectors = commas(args.runs)

    questions = [word for word in selectors if word in COMMANDS or word == "sql"]
    selectors = [word for word in selectors if word not in questions]
    for word in questions:
        named = " ".join(selectors) or "<run>"
        print("  hist: %r is a question, not a run. Either of these asks it:"
              "\n          sgpu sweep query %s --run %s" % (word, word, named), file=sys.stderr)
        if word == "actions":
            print("          sgpu sweep query hist %s --actions" % named, file=sys.stderr)
    known = known_runs(db, "job_observations")
    wanted, complaints = pick_runs(known, selectors) if selectors else (known, [])
    for complaint in complaints:
        print("  hist: %s" % complaint, file=sys.stderr)
    if selectors and not wanted:
        raise _matched_none("hist", repr(",".join(selectors)))
    if args.jobids:
        if not selectors:
            raise settings.ConfigError(
                "hist --jobids needs a run: `hist 3 --jobids`, `hist 2-5 --jobids`"
                " or `hist <run_id> --jobids`")
        rows, headers, others = job_rows(db, args, runs=wanted)
        print_jobids(rows, headers)
        note_other_jobs(others)
        return

    decided = _has(db, "round_health", "healthy")
    with contextlib.ExitStack() as picks:
        where = (" WHERE s.run_id IN (%s)" % picks.enter_context(_picked(db, wanted))
                 if selectors else "")
        rows, headers = query(db, """
            SELECT s.run_id, COUNT(DISTINCT s.partition) AS partitions,
                   SUM(s.jobs) AS jobs, SUM(s.qualified) AS confirmed,
                   CASE WHEN COUNT(DISTINCT s.verdict_window) > 1 THEN 'mixed'
                        WHEN MAX(s.verdict_window) = '' THEN '?'
                        ELSE MAX(s.verdict_window) END AS window,
                   MAX(s.loaded_at) AS loaded,
                   %s AS health
            FROM sweep_runs s%s%s GROUP BY s.run_id ORDER BY s.run_id DESC LIMIT ?"""
            % ("CASE MAX(r.healthy) WHEN 1 THEN 'yes' WHEN 0 THEN 'NO' ELSE '?' END"
               if decided else "'?'",
               "\n            LEFT JOIN round_health r ON r.run_id = s.run_id" if decided else "",
               where), (args.limit,))

    place = {run: number for number, run in enumerate(known, 1)}
    if args.csv:
        rows = [[place.get(row[0], "?")] + list(row) for row in rows]
        headers = ["#"] + list(headers)
    else:
        rows = [[place.get(row[0], "?"), _shown(row[0])] + list(row) for row in rows]
        headers = ["#", "when"] + list(headers)

    if selectors:
        show(rows, headers, args.csv)
        if not args.csv:
            print()
        rows, headers, others = job_rows(db, args, runs=wanted, health=True)
        show(rows, headers, args.csv, _footer(tally(rows, headers), columns_note(args)))
        note_other_jobs(others)
        return

    show(rows, headers, args.csv,
         "name runs by # or run_id: `hist 3`, `hist 2-5`, `hist <run_id>`;"
         " a date prefix takes a day. Naming one lists its jobs.\n"
         "gaps between run_ids are sweeps that did not run, or did not load.\n"
         "window is the span each run judged over; '?' predates it being recorded.")


def cmd_actions(db, args) -> None:
    if args.start and len(commas(args.job)) != 1:
        raise settings.ConfigError("--start picks one job of a job ID, so it needs exactly one --job ID")
    since, until = window(args)
    if not args.run and not since and not until and not args.start:
        args.run = [LATEST]
    elif args.run:
        _choose_runs(db, args, "job_actions", "actions")
    warn_unmatched(db, args, "job_actions", "actions")
    with narrow(db, args, "job_actions", "a.") as (join, where, values):
        more, held = filters(("a.status", args.status), ("a.action", args.action))
        where += more
        values += held
        rows, headers = query(db, """
            SELECT a.user, a.partition, a.jobid, a.action, a.status, a.target, a.detail,
                   a.decided_at, %s AS job_start
            FROM job_actions a%s
            WHERE 1=1%s
            ORDER BY %s""" % (_action_start(db), join, where, "a.user, a.partition, a.jobid, a.action"
                          if args.by_user else "a.decided_at DESC, a.user, a.jobid"),
            values)

    selected_others = {}
    if args.start and rows:
        index = headers.index("job_start")
        starts = {row[index] for row in rows}
        chosen = _pick_start(commas(args.job)[0], starts, args.start)
        rows = [row for row in rows if row[index] == chosen]
        other = sorted(starts - {chosen}, reverse=True)
        if other:
            selected_others[commas(args.job)[0]] = (chosen, other)
    rows, headers, others = newest_jobs(rows, headers, args.limit)
    others = selected_others if rows and selected_others else others

    if args.jobids:
        print_jobids(rows, headers)
        note_other_jobs(others, "actions")
        return
    note = ("planned = decided, not carried out; that is the default. Carrying out an action"
            " needs `--kill execute` or `--email execute` on the command line.")
    if list(args.run or []) == [LATEST] and not since and not until:
        showing = [row[0] for row in query(db, """
            SELECT DISTINCT a.run_id FROM job_actions a
            JOIN (SELECT partition, MAX(run_id) AS run_id
                  FROM job_actions GROUP BY partition) newest
              ON a.partition = newest.partition AND a.run_id = newest.run_id
            ORDER BY a.run_id DESC""")[0]]
        note = ("showing each partition's newest run: %s.\n  `--run <run_id>`, `--run 2-5` or"
                " `--since 7d` for more; this table keeps\n  every round ever decided.\n  "
                % (", ".join(showing) or "none") + note)
    named = columns_note(args, "job_actions")
    if named:
        note = "%s\n  %s" % (named, note)
    if not args.by_user or args.csv:
        show(rows, headers, args.csv, note)
        note_other_jobs(others, "actions")
        return

    if not rows:
        print("  (nothing)")
        return
    for user, block in itertools.groupby(rows, key=operator.itemgetter(0)):
        mine = [row[1:] for row in block]
        print("  %s; %d job(s)" % (user, len({row[1] for row in mine})))
        show(mine, headers[1:], False)
        print()
    print("  %s" % note)
    note_other_jobs(others, "actions")


_FIGURES = """
       (SELECT GROUP_CONCAT(m.metric || '=' || m.mean, CHAR(10))
          FROM observation_sweep_metrics AS m
         WHERE m.run_id = {a}.run_id AND m.partition = {a}.partition AND m.jobid = {a}.jobid)
           AS metric_pairs,
       (SELECT COUNT(DISTINCT u.unit)
          FROM observation_metrics AS u
         WHERE u.run_id = {a}.run_id AND u.partition = {a}.partition AND u.jobid = {a}.jobid
           AND u.unit LIKE '%%:%%') AS gpus"""

_NOTICES = """
SELECT k.jobid, k.action, k.status, k.decided_at, k.run_id, k.partition, k.user,
       k.target, k.batch, k.detail,
       COALESCE(o.name, '')    AS name,
       COALESCE(o.summary, '') AS summary,
       COALESCE(o.account, '') AS account,{figures},
       %s AS start_s, %s AS jobid_raw
  FROM job_actions AS k%s
  LEFT JOIN job_observations AS o
         ON o.run_id = k.run_id AND o.partition = k.partition AND o.jobid = k.jobid
 WHERE k.action = 'kill'%s
 ORDER BY k.user, k.partition, k.jobid
""".format(figures=_FIGURES.format(a="k"))

_UNSENT = ("\n   AND NOT EXISTS (SELECT 1 FROM job_actions AS e"
           "\n                    WHERE e.jobid = {a}.jobid AND e.action = 'email'"
           "\n                      AND {same}"
           "\n                      AND {told}{source}{later})")

_BEFORE_THE_CANCEL = ("\n                      AND NOT ({a}.status = 'done'"
                      " AND e.decided_at < {a}.decided_at)")

_WARNING_LIST = ", ".join("'%s'" % word for word in WARNINGS)
_SAME_NOTICE = ("\n                      AND (? IN ({w}) OR e.source not IN ({w}))"
                .format(w=_WARNING_LIST))

_MAYBE_SENT_LIST = ", ".join("'%s'" % word for word in MAYBE_SENT)

_MAX_VARIABLES = 999


def _has(db, table: str, column: str) -> bool:
    return any(row[1] == column for row in db.execute("PRAGMA table_info(%s)" % table))


def _start(db, alias="o."):
    if _has(db, "job_observations", "start_s"):
        return "COALESCE(%sstart_s, 0)" % alias
    return "CAST(0 AS INTEGER)"


def _action_start(db, alias="a."):
    if not _has(db, "job_actions", "start_s"):
        return "0"
    return ("CASE WHEN {a}start_s <> 0 THEN {a}start_s ELSE COALESCE("
            "(SELECT MAX(b.start_s) FROM job_actions AS b WHERE b.jobid = {a}jobid"
            " AND b.user = {a}user"
            " AND b.start_s <= CAST(strftime('%s', {a}decided_at) AS INTEGER)), 0) END"
            ).format(a=alias)


def _idle_gpus(db) -> str:
    if all(_has(db, "job_observations", column)
           for column in ("job_kind", "cpus_idle", "cpus_alloc", "gpus_idle", "gpus_alloc")):
        return ("CASE WHEN o.job_kind = 'cpu' THEN"
                " (CASE WHEN o.cpus_idle IS NULL THEN ''"
                " ELSE o.cpus_idle || '/' || o.cpus_alloc || ' CPUs' END)"
                " WHEN o.gpus_idle IS NULL THEN '' ELSE o.gpus_idle || '/' || o.gpus_alloc END")
    if not (_has(db, "job_observations", "gpus_idle")
            and _has(db, "job_observations", "gpus_alloc")):
        return "''"
    return ("CASE WHEN o.gpus_idle IS NULL THEN ''"
            " ELSE o.gpus_idle || '/' || o.gpus_alloc END")


def _idle_rule(db, table: str, alias: str) -> str:
    if not _has(db, table, "idle_rule"):
        return "''"
    return "COALESCE(NULLIF(%s.idle_rule, ''), 'all')" % alias


def _has_source(db) -> bool:
    return _has(db, "job_actions", "source")


def _told(db) -> str:
    """SQL true for a notice row that counts as sent: delivered, or perhaps delivered."""
    if not _has(db, "job_actions", "outcome"):
        return "e.status = ?"
    return "(e.status = ? OR e.outcome IN (%s))" % _MAYBE_SENT_LIST


def _runs_recorded(db, table: str) -> bool:
    return _has(db, "job_actions", "start_s") and _has(db, table, "start_s")


def _ids(job: tuple) -> set[str]:
    """The ids a job, (jobid, user, start_s) or (jobid, user, start_s, jobid_raw), goes by.

    They are the id it was observed under and, when recorded, Slurm's raw id of the job, which
    differs for an element of a job array: ``<array id>_<index>`` and its own raw id.
    """
    return {str(name) for name in tuple(job[:1]) + tuple(job[3:4]) if name}


def same_job(one: tuple, other: tuple, lineage: requeues.Lineage | None = None) -> bool:
    """Whether two records, each (jobid, user, start_s) or (jobid, user, start_s, jobid_raw),
    are about the same job.

    They name one job id when they share one of their :func:`_ids`, so the raw id of an element
    of a job array and its ``<array id>_<index>`` id are one job id, while another element of
    the array is another. They are about one job when they name the same run. Records of one
    user's job id about two runs are about one job when Slurm's accounting puts the earlier run
    in the later run's lineage of restarts; ``lineage`` asks it, and without an answer they are
    taken for two jobs, so that the owner is told rather than missed. When either start is
    unknown (0), as in a record from before start times were kept, the user alone decides.
    """
    return bool(_ids(one) & _ids(other)) and _of_one_job(one, other, lineage)


def _of_one_job(one: tuple, other: tuple, lineage: requeues.Lineage | None = None) -> bool:
    """Whether two records that name one job id are about one job, on the terms of same_job."""
    jobid, user, start = one[:3]
    other_user, other_start = other[1:3]
    if start and start == other_start:
        return True
    if user != other_user:
        return False
    if not start or not other_start:
        return True
    return lineage is not None and lineage.same_job(jobid, start, other_start) is True


def _same_job(db, row: str, job: str, table: str) -> str:
    """SQL true when job_actions row ``row`` is about job ``job``, an alias into ``table``.

    It holds for the same run, and for the same user's job of that id when a start is unknown.
    SQL cannot ask accounting, so whether a notice about another run of the user's job covers
    it is left to same_job with a lineage. A store that records no start times is matched by
    the user alone.
    """
    if not _runs_recorded(db, table):
        return "%s.user = %s.user" % (row, job)
    return ("((%(r)s.start_s <> 0 AND %(r)s.start_s = %(j)s.start_s)"
            " OR (%(r)s.user = %(j)s.user AND (%(r)s.start_s = 0"
            " OR COALESCE(%(j)s.start_s, 0) = 0)))"
            % {"r": row, "j": job})


def _same_run(db, row: str, job: str, table: str) -> str:
    """SQL true when job_actions row ``row`` is about the same run as job ``job``.

    When either start time is unknown, the same user's job of that id stands in for it.
    """
    if not _runs_recorded(db, table):
        return "%s.user = %s.user" % (row, job)
    return ("CASE WHEN %(r)s.start_s <> 0 AND COALESCE(%(j)s.start_s, 0) <> 0"
            " THEN %(r)s.start_s = %(j)s.start_s ELSE %(r)s.user = %(j)s.user END"
            % {"r": row, "j": job})


def _same_id(db, row: str, job: str, table: str) -> str:
    """SQL true when job_actions row ``row`` and job ``job``, an alias into ``table``, share a
    job id: the jobid or jobid_raw of one is the jobid or jobid_raw of the other, as
    :func:`_ids` has it, so either id of an element of a job array names it."""
    return ("(%(r)s.jobid IN (%(j)s.jobid, %(jr)s)"
            " OR (%(rr)s <> '' AND %(rr)s IN (%(j)s.jobid, %(jr)s)))"
            % {"r": row, "j": job, "rr": _raw_of(db, "job_actions", row),
               "jr": _raw_of(db, table, job)})


def _unsent_clause(db, alias: str, table: str, source: str,
                   kills: bool = False) -> tuple[str, list]:
    """A notice sent before a kill decision was carried out does not count for that kill."""
    later = _BEFORE_THE_CANCEL.format(a=alias) if kills else ""
    parts = dict(a=alias, same=_same_job(db, "e", alias, table), told=_told(db), later=later)
    if not _has_source(db):
        return _UNSENT.format(source="", **parts), [DONE]
    return _UNSENT.format(source=_SAME_NOTICE, **parts), [DONE, source]


_OBSERVED = """
SELECT o.run_id, o.partition, o.jobid, o.name, o.user, o.account,
       o.label, o.verdict, o.withheld, o.qualified, o.summary, o.observed_at,
       {{gpu}}{{evidence}}{{raw}}{{cpu}}{figures}
  FROM job_observations AS o%s
 WHERE 1=1%s
 ORDER BY o.partition, o.jobid, o.run_id DESC
""".format(figures=_FIGURES.format(a="o"))

_GPU_COLUMNS = ("o.gpu_label, o.gpu_verdict, o.gpu_qualified,"
                " o.timelimit_s, o.timelimit, o.cpus_alloc, o.mem_alloc_bytes,"
                " o.gpus_alloc AS alloc_gpus, o.nodes,")
_GPU_ABSENT = ("'' AS gpu_label, '' AS gpu_verdict, 0 AS gpu_qualified,"
               " NULL AS timelimit_s, '' AS timelimit, 0 AS cpus_alloc,"
               " 0 AS mem_alloc_bytes, 0 AS alloc_gpus, 0 AS nodes,")
_CPU_COLUMNS = ("o.job_kind, o.cpu_label, o.cpu_verdict, o.cpu_qualified,"
                " o.cpu_busy_cores, o.cpus_idle, o.cpu_idle_count, o.cpu_idle_s,")
_CPU_ABSENT = ("'' AS job_kind, '' AS cpu_label, '' AS cpu_verdict, 0 AS cpu_qualified,"
               " NULL AS cpu_busy_cores, NULL AS cpus_idle, NULL AS cpu_idle_count,"
               " NULL AS cpu_idle_s,")
_EVIDENCE_COLUMNS = " o.start_s, o.idle_now_s, o.min_idle_s, o.idle_evidence,"
_EVIDENCE_ABSENT = (" NULL AS start_s, NULL AS idle_now_s, NULL AS min_idle_s,"
                    " '' AS idle_evidence,")


def _raw_of(db, table: str, alias: str) -> str:
    """The SQL for a row's jobid_raw: the column, or '' in a store from before it."""
    return "%s.jobid_raw" % alias if _has(db, table, "jobid_raw") else "''"


def observed_sql(db, idle: bool = False) -> str:
    """Binds _OBSERVED to this store. connect() never migrates, so old stores need literals."""
    extra = ""
    if idle:
        extra = " %s AS gpus_idle, %s AS idle_rule," % (
            "o.gpus_idle" if _has(db, "job_observations", "gpus_idle") else "NULL",
            "o.idle_rule" if _has(db, "job_observations", "idle_rule") else "''")
    return _OBSERVED.format(
        gpu=_GPU_COLUMNS if _has(db, "job_observations", "gpu_qualified") else _GPU_ABSENT,
        cpu=_CPU_COLUMNS if _has(db, "job_observations", "cpu_qualified") else _CPU_ABSENT,
        evidence=(_EVIDENCE_COLUMNS if _has(db, "job_observations", "start_s")
                  else _EVIDENCE_ABSENT),
        raw=" %s AS jobid_raw," % _raw_of(db, "job_observations", "o") + extra)


def observed(db, runs: Sequence[str], partition: str = "") -> list[dict]:
    with run_clause(db, list(runs), "job_observations", "o.") as (join, where, values):
        if partition:
            where += " AND o.partition = ?"
            values = list(values) + [partition]
        rows, headers = query(db, observed_sql(db, idle=True) % (join, where), values)
    found = [dict(zip(headers, row)) for row in rows]
    newest: dict[str, str] = {}
    for record in found:
        if record["run_id"] > newest.get(record["partition"], ""):
            newest[record["partition"]] = record["run_id"]
    out = []
    for record in found:
        if record["run_id"] != newest[record["partition"]]:
            continue
        record["qualified"] = bool(record.get("qualified"))
        record["gpu_qualified"] = bool(record.get("gpu_qualified"))
        record["cpu_qualified"] = bool(record.get("cpu_qualified"))
        record["sweep_metrics"] = metric_pairs(record.pop("metric_pairs") or "")
        out.append(record)
    return out


_HEALTH_EVIDENCE = ", h.judged_labels, h.problem_nodes, h.silent_nodes"
_HEALTH_EVIDENCE_ABSENT = ", '' AS judged_labels, '' AS problem_nodes, '' AS silent_nodes"


def _snapshot_of(text) -> dict:
    """The whole snapshot a row keeps, or an empty one when it keeps none that reads as one."""
    try:
        found = json.loads(text or "{}")
    except (TypeError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def health_rows(db, runs: Sequence[str], partition: str) -> dict | None:
    """The newest stored health snapshot of a partition, shaped as the sweep wrote it.

    The whole snapshot the row keeps gives every field, and the row's columns replace the
    fields they hold. A row stored before the store kept whole snapshots gives only its
    columns, which the kill stage refuses as a snapshot it cannot judge again. A stored
    ``healthy`` other than the integer 0 or 1, as a table without the schema's check can hold,
    reads as refused, with the reason naming what was stored.
    """
    evidence = (_HEALTH_EVIDENCE if _has(db, "sweep_health", "judged_labels")
                else _HEALTH_EVIDENCE_ABSENT)
    evidence += (", h.snapshot" if _has(db, "sweep_health", "snapshot")
                 else ", '' AS snapshot")
    with run_clause(db, list(runs), "sweep_health", "h.") as (join, where, values):
        rows, headers = query(db, """
            SELECT h.run_id, h.partition, h.healthy, h.reasons, h.window, h.swept_at%s
              FROM sweep_health AS h%s
             WHERE h.partition = ?%s
             ORDER BY h.swept_at DESC LIMIT 1""" % (evidence, join, where),
            [partition] + list(values))
    if not rows:
        return None
    found = dict(zip(headers, rows[0]))
    kept = _snapshot_of(found.pop("snapshot"))
    flag = found.get("healthy")
    if flag is None:
        return {}
    found["reasons"] = [r for r in (found.get("reasons") or "").splitlines() if r]
    stored = isinstance(flag, int) and flag in (0, 1)
    found["healthy"] = stored and bool(flag)
    if not stored:
        found["reasons"] = ["the stored healthy flag of run %s is %r, not 0 or 1, so the "
                            "snapshot cannot say that the round was healthy"
                            % (found.get("run_id"), flag)]
    found["judged_labels"] = [w for w in (found.get("judged_labels") or "").split(",") if w]
    found["problem_nodes"] = json.loads(found.get("problem_nodes") or "{}")
    found["silent_nodes"] = json.loads(found.get("silent_nodes") or "[]")
    return {**kept, **found}


def round_row(db, run_id: str) -> dict | None:
    """The stored round record of a run, ``healthy`` from the row; None when it has none."""
    if not _has(db, "round_health", "snapshot"):
        return None
    row = db.execute("SELECT healthy, snapshot FROM round_health WHERE run_id = ?",
                     (run_id,)).fetchone()
    if row is None:
        return None
    return {**_snapshot_of(row[1]), "run_id": run_id, "healthy": bool(row[0])}


def gate_refusal(db, run_id: str, partition: str) -> str | None:
    """Why nothing may act on run ``run_id`` of ``partition``, or None when both gates passed."""
    found = health_rows(db, [run_id], partition)
    if not found:
        return "run %s of %s was never judged by the health gate" % (run_id, partition)
    if not found["healthy"]:
        return "health gate refused run %s of %s: %s" % (
            run_id, partition, "; ".join(found["reasons"]))
    decision = round_row(db, run_id)
    if decision is None:
        return "run %s has no round decision" % run_id
    if not decision["healthy"]:
        return "round gate refused run %s: %s" % (run_id, "; ".join(decision.get("reasons") or []))
    return None


def wasteful(db, runs: Sequence[str] = (), since: str = "",
             unsent: bool = True, column: str = "qualified",
             source: str = WASTEFUL, lineage: requeues.Lineage | None = None,
             canceled: Sequence[tuple] = ()) -> list[dict]:
    """The confirmed observations of the runs, one per job, the newest of each.

    With ``unsent``, a job whose owner already has a notice that covers it is left out; whether
    a notice about another run of the job does is asked of ``lineage``. A job that one of
    ``canceled``, each (jobid, user, start_s, jobid_raw), is about is left out too, under any id
    that its observations or the cancellation go by: its owner is told of the cancellation.
    """
    if not _has(db, "job_observations", column):
        return []
    with run_clause(db, list(runs), "job_observations", "o.") as (join, where, values):
        if since:
            where += " AND o.observed_at >= ?"
            values = list(values) + [since_instant(since)]
        if unsent:
            clause, extra = _unsent_clause(db, "o", "job_observations", source)
            where += clause
            values = list(values) + extra
        rows, headers = query(
            db, observed_sql(db, idle=True) % (join, " AND o.%s = 1" % column + where),
            values)
    found = [dict(zip(headers, row)) for row in rows]

    def identity(record: dict) -> tuple[str, str, int, str]:
        return (str(record["jobid"]), str(record["user"]), start_of(record.get("start_s")),
                str(record.get("jobid_raw") or ""))

    links = _links(db, [identity(record) for record in found])
    if unsent:
        found = _uncovered(db, found, identity, lambda record: "", source, lineage, links)
    out = _per_job(found, identity, lambda record: record["run_id"], lineage, canceled, links)
    for record in out:
        record[column] = True
        record["sweep_metrics"] = metric_pairs(record.pop("metric_pairs") or "")
    return out


def notices_sql(statuses: Sequence[str] = NOTIFIABLE,
                chosen: tuple[str, str, list] = ("", "", []),
                since: str = "", unsent: tuple[str, list] | None = None,
                start: str = "0", raw: str = "''") -> tuple[str, list]:
    """The pending notices' query and its values; ``chosen`` is what :func:`run_clause` gives
    for job_actions as ``k``, whose block the query must run in."""
    join, where, values = chosen
    values = list(values)
    where += "\n   AND k.status IN (%s)" % ", ".join("?" * len(statuses))
    values += list(statuses)
    where += "\n   AND COALESCE(k.detail, '') != ?"
    values.append(NO_SECOND_SOURCE)
    if since:
        where += "\n   AND k.decided_at >= ?"
        values.append(since)
    if unsent:
        clause, extra = unsent
        where += clause
        values += extra
    return _NOTICES % (start, raw, join, where), values


def _jobs(records: Sequence[tuple], lineage: requeues.Lineage | None = None) -> list[int]:
    """The job each record, (jobid, user, start_s, jobid_raw), is about, as a number that the
    records of one job share.

    A record is of a job when it names one of the ids that the job's records name, and it and
    the job's first record are about one job on the terms of same_job, asking ``lineage``. So
    when one record of an element of a job array names both its raw id and its
    ``<array id>_<index>`` id, the records that name only one of them are of its job too,
    whatever their order. Two jobs that come to share an id are one job when their first
    records are about one job.
    """
    first: list[tuple] = []
    names: list[set[str]] = []
    into: list[int] = []
    under: dict[str, set[int]] = {}

    def now(job: int) -> int:
        while into[job] != job:
            job = into[job]
        return job

    of: list[int] = []
    for record in records:
        ids = _ids(record)
        held = sorted({now(at) for name in ids for at in under.get(name, ())})
        job = next((at for at in held if _of_one_job(first[at], record, lineage)), len(first))
        if job == len(first):
            first.append(record)
            names.append(set())
            into.append(job)
        of.append(job)
        learned = ids - names[job]
        while learned:
            names[job] |= learned
            for name in learned:
                under.setdefault(name, set()).add(job)
            others = sorted({now(at) for name in learned for at in under[name]} - {job})
            learned = set()
            for other in others:
                if _of_one_job(first[job], first[other], lineage):
                    into[other] = job
                    learned |= names[other] - names[job]
    return [now(job) for job in of]


def _per_job(items: list, identity: Callable, rank: Callable,
             lineage: requeues.Lineage | None = None, apart: Sequence[tuple] = (),
             known: Sequence[tuple] = ()) -> list:
    """The best of ``items`` for each job they are about, in their order.

    ``identity`` gives an item's (jobid, user, start_s, jobid_raw), and :func:`_jobs`, asking
    ``lineage``, says which items are of one job. ``rank`` orders the items of one job, and the
    first of the best is kept. ``known`` are more such identities, from :func:`_links`, whose
    ids count among the ids of the job they are about. No item is kept of a job that one of
    ``apart``, more such identities, is about; their ids count too.
    """
    jobs = _jobs([identity(item) for item in items] + list(known) + list(apart), lineage)
    left_out = set(jobs[len(items) + len(known):])
    best: dict[int, int] = {}
    for index, item in enumerate(items):
        job = jobs[index]
        if job not in left_out and (job not in best or rank(items[best[job]]) < rank(item)):
            best[job] = index
    kept = set(best.values())
    return [item for index, item in enumerate(items) if index in kept]


def _one_per_job(rows: list, headers: Sequence[str],
                 lineage: requeues.Lineage | None = None, known: Sequence[tuple] = ()) -> list:
    """One decision per job, since the runs of a requeued job are one job to its owner.

    A cancellation is kept over a plan, and otherwise the newest decision is. ``known`` is as
    for :func:`_per_job`.
    """
    at = {name: index for index, name in enumerate(headers)}
    return _per_job(rows,
                    lambda row: (row[at["jobid"]], row[at["user"]], start_of(row[at["start_s"]]),
                                 str(row[at["jobid_raw"]] or "")),
                    lambda row: (row[at["status"]] == DONE, row[at["decided_at"]]), lineage,
                    known=known)


def _batches(ids: Sequence[str], columns: Sequence[str],
             fixed: int) -> Iterator[tuple[str, list[str]]]:
    """``ids`` in batches, each as SQL true of a row whose ``columns`` hold one of the batch, and
    the values that SQL binds.

    Each id is bound once for every column, so a batch is small enough that with ``fixed``
    other values a statement binds at most _MAX_VARIABLES, the most an SQLite build before 3.32
    takes.
    """
    size = (_MAX_VARIABLES - fixed) // len(columns)
    for first in range(0, len(ids), size):
        chunk = list(ids[first:first + size])
        marks = ", ".join("?" * len(chunk))
        yield ("(%s)" % " OR ".join("%s IN (%s)" % (column, marks) for column in columns),
               chunk * len(columns))


def _links(db, jobs: Sequence[tuple]) -> list[tuple[str, str, int, str]]:
    """The stored records that name an id of one of ``jobs`` beside another id, each (jobid,
    user, start_s, jobid_raw).

    They are the observations and actions of any round that name an element of a job array by
    both its ``<array id>_<index>`` id and its raw id, so they show which ids are one job's
    when the records at hand name only one: one from a round outside the window, or one that a
    notice already covers. Both ids are indexed in both tables.
    """
    names = sorted({name for job in jobs for name in _ids(job)})
    found: set[tuple[str, str, int, str]] = set()
    for table in ("job_observations", "job_actions"):
        if not names or not _has(db, table, "jobid_raw"):
            continue
        began = "start_s" if _has(db, table, "start_s") else "0"
        for about, wanted in _batches(names, ("jobid", "jobid_raw"), 0):
            for jobid, user, start, raw in db.execute(
                    "SELECT DISTINCT jobid, user, %s, jobid_raw FROM %s"
                    " WHERE jobid_raw <> '' AND jobid_raw <> jobid AND %s"
                    % (began, table, about), wanted):
                found.add((str(jobid), str(user), start_of(start), str(raw)))
    return sorted(found)


def _sent_notices(db, ids: Sequence[str],
                  source: str) -> dict[str, list[tuple[tuple[str, str, int, str], str]]]:
    """The notices of this kind sent about these job ids, ((jobid, user, start_s, jobid_raw),
    decided_at), each under every one of its :func:`_ids`.

    A notice is about one of the ids when it names it as its job id or as its raw id. A notice
    that may have been delivered, recorded as sending or unknown, counts as sent. The ids are
    asked in :func:`_batches`.
    """
    same, extra = (_SAME_NOTICE, [source]) if _has_source(db) else ("", [])
    began = "e.start_s" if _has(db, "job_actions", "start_s") else "0"
    raw = _raw_of(db, "job_actions", "e")
    fixed = [DONE] + extra
    sent: dict[str, list[tuple[tuple[str, str, int, str], str]]] = {}
    for about, wanted in _batches(ids, ["e.jobid"] + ([raw] if raw != "''" else []),
                                  len(fixed)):
        for jobid, user, start, alias, decided_at in db.execute(
                "SELECT e.jobid, e.user, %s, %s, e.decided_at FROM job_actions AS e"
                " WHERE e.action = 'email' AND %s%s AND %s"
                % (began, raw, _told(db), same, about),
                fixed + wanted):
            told = (jobid, user, start_of(start), str(alias or ""))
            for name in _ids(told):
                sent.setdefault(name, []).append((told, decided_at))
    return sent


def _covered(job: tuple, since: str, sent: dict, under: dict[str, list[tuple]],
             lineage: requeues.Lineage | None) -> bool:
    """Whether a notice in ``sent``, sent at ``since`` or later, covers ``job``.

    The notice covers the job when the two are about one job on the terms of same_job and the
    notice names one of the job's ids, or an id that a stored record of the same job, in
    ``under`` by its ids, names beside one of them. ``lineage`` is asked about a stored record
    of another run only when a notice names the id it would add.
    """
    own = _ids(job)

    def told(names: set[str]) -> bool:
        return any(decided >= since and _of_one_job(job, notice, lineage)
                   for name in names for notice, decided in sent.get(name, []))

    return told(own) or any(
        any(name in sent for name in _ids(link) - own) and _of_one_job(job, link, lineage)
        and told(_ids(link) - own)
        for name in own for link in under.get(name, []))


def _uncovered(db, items: list, identity: Callable, canceled_at: Callable, source: str,
               lineage: requeues.Lineage | None, links: Sequence[tuple] = ()) -> list:
    """The items whose job no sent notice of this kind covers, on the terms of :func:`_covered`.

    ``identity`` gives an item's (jobid, user, start_s, jobid_raw), and ``canceled_at`` when its
    job was canceled, or "": a notice sent before a cancellation does not cover it. ``links``
    are the stored records from :func:`_links` about the items. The SQL already leaves out what
    a notice about the same run under the same job id covers; this also finds a notice under
    the other id of an element of a job array, whether an item or a stored record names that
    id, and asks ``lineage`` about notices on other runs of the job.
    """
    jobs = [identity(item) for item in items]
    under: dict[str, list[tuple]] = {}
    for link in links:
        for name in _ids(link):
            under.setdefault(name, []).append(link)
    sent = _sent_notices(db, sorted({name for job in list(jobs) + list(links)
                                     for name in _ids(job)}), source)
    return [item for item, job in zip(items, jobs)
            if not _covered(job, canceled_at(item), sent, under, lineage)]


def pending_notices(db, since: str, runs: Sequence[str] = (), unsent: bool = True,
                    statuses: Sequence[str] = NOTIFIABLE, source: str = DECIDED,
                    lineage: requeues.Lineage | None = None) -> tuple[list, list[str]]:
    start = "k.start_s" if _has(db, "job_actions", "start_s") else "0"
    with run_clause(db, list(runs), "job_actions", "k.") as chosen:
        rows, headers = query(db, *notices_sql(
            statuses, chosen, since_instant(since),
            _unsent_clause(db, "k", "job_actions", source, kills=True) if unsent else None,
            start, _raw_of(db, "job_actions", "k")))
    at = {name: index for index, name in enumerate(headers)}

    def identity(row: Sequence) -> tuple[str, str, int, str]:
        return (str(row[at["jobid"]]), str(row[at["user"]]), start_of(row[at["start_s"]]),
                str(row[at["jobid_raw"]] or ""))

    links = _links(db, [identity(row) for row in rows])
    if unsent:
        rows = _uncovered(db, rows, identity,
                          lambda row: row[at["decided_at"]] if row[at["status"]] == DONE else "",
                          source, lineage, links)
    return _one_per_job(rows, headers, lineage, links), headers


def notified(db, jobs: Sequence[tuple], source: str = DECIDED,
             lineage: requeues.Lineage | None = None) -> set[tuple]:
    """The jobs among these whose owners were already sent a notice of this kind.

    A job is (jobid, user, start_s) or (jobid, user, start_s, jobid_raw). A notice covers it on
    the terms of :func:`_covered`, under either id of an element of a job array, whether the
    job or a stored record names that id, and asks ``lineage`` about a notice on another run of
    the job.
    """
    wanted = sorted({(str(job[0]), str(job[1]), start_of(job[2]))
                     + tuple(str(raw or "") for raw in job[3:4]) for job in jobs})
    return set(wanted) - set(_uncovered(db, wanted, lambda job: job, lambda job: "", source,
                                        lineage, _links(db, wanted)))


def first_warning(db, jobid: str, start_s, source: str = CPU_WASTEFUL) -> str | None:
    """The time of the oldest sent notice of ``source`` for this run of the job, or None."""
    start = start_of(start_s)
    columns = {row[1] for row in db.execute("PRAGMA table_info(job_actions)")}
    if not start or not {"source", "start_s"} <= columns:
        return None
    row = db.execute("SELECT MIN(decided_at) FROM job_actions WHERE action = ? AND status = ?"
                     " AND source = ? AND jobid = ? AND CAST(start_s AS INTEGER) = ?",
                     (EMAIL, DONE, source, str(jobid), start)).fetchone()
    return row[0] if row else None


def cmd_pending_notices(db, args) -> None:
    rows, headers = pending_notices(db, args.since, lineage=requeues.Lineage())
    wanted = ("user", "partition", "jobid", "status", "name", "decided_at")
    keep = [headers.index(name) for name in wanted]
    show([[row[i] for i in keep] for row in rows], list(wanted), args.csv,
         "each of these would get one notice from `sgpu sweep run --email execute --since %s`."
         " A job whose notice was actually sent can never appear here again; one that was"
         " skipped for want of an address will, once the address exists." % args.since)


ROUND_HEADERS = ["run_id", "decided_at", "healthy", "judged", "refused", "classified",
                 "confirmed", "unchecked", "reasons"]

CHECK_HEADERS = ["run_id", "partition", "check", "scope", "outcome", "message"]


def _health_ledger(db, args) -> None:
    """The stored round decisions with ``--round``, the stored checks with ``--checks``."""
    table, headers = (("round_health", ROUND_HEADERS) if args.round
                      else ("health_checks", CHECK_HEADERS))
    if not _has(db, table, "run_id"):
        show([], headers, args.csv)
        return
    if args.run:
        _choose_runs(db, args, "sweep_health", "health")
    runs = commas(args.run)
    if runs == [LATEST]:
        runs = [row[0] for row in db.execute("SELECT MAX(run_id) FROM %s" % table) if row[0]]
    with run_clause(db, runs, table, "t.") as (join, where, held):
        values = list(held)
        if args.round:
            columns = ("t.run_id, t.decided_at,"
                       " CASE t.healthy WHEN 1 THEN 'yes' WHEN 0 THEN 'NO' ELSE '?' END,"
                       " t.partitions_judged, t.partitions_refused, t.classified_jobs,"
                       " t.confirmed_jobs, t.unchecked, t.reasons")
            when, refused, order = "t.decided_at", " AND t.healthy = 0", "t.run_id DESC"
        else:
            columns = "t.run_id, t.partition, t.check_name, t.scope, t.outcome, t.message"
            when, refused = "t.run_id", " AND t.outcome = 'refused'"
            order = "t.run_id DESC, t.partition, t.check_name"
            for clause, named in (whoever(list(args.terms or []), "t.", ("partition",)),
                                  filters(("t.partition", args.partition))):
                where += clause
                values += named
        where = bounded(where, values, when, *window(args))
        rows = db.execute("SELECT %s FROM %s t%s WHERE 1=1%s%s ORDER BY %s LIMIT ?" % (
            columns, table, join, where, refused if args.unhealthy else "", order),
            values + [args.limit]).fetchall()
    show(rows, headers, args.csv)


def cmd_health(db, args) -> None:
    if args.round or args.checks:
        _health_ledger(db, args)
        return
    if args.run:
        _choose_runs(db, args, "sweep_health", "health")
    warn_unmatched(db, args, "sweep_health", "health")
    counted = _has(db, "sweep_health", "power_gpus")
    with narrow(db, args, "sweep_health", "h.") as (join, where, values):
        if args.unhealthy:
            where += " AND h.healthy = 0"
        rows, headers = query(db, """
            SELECT h.swept_at, h.partition,
                   slurm_jobs   AS slurm,
                   classified_jobs AS seen,
                   measured_jobs AS measured,
                   qualified_jobs AS confirmed,
                   CASE WHEN classified_jobs > 0
                        THEN ROUND(100.0 * qualified_jobs / classified_jobs, 1) END AS pct,
                   %s AS dark,
                   %s AS gpus,
                   CASE WHEN identity_ok = 1 THEN '' ELSE 'squeue failed' END AS slurm_ok,
                   CASE healthy WHEN 1 THEN 'yes' WHEN 0 THEN 'NO' ELSE '?' END AS healthy,
                   reasons, %s AS idle_rule
            FROM sweep_health h%s
            WHERE 1=1%s
            ORDER BY h.swept_at DESC, h.partition
            LIMIT ?""" % ("zero_power_gpus" if counted else "NULL",
                          "power_gpus" if counted else "NULL",
                          _idle_rule(db, "sweep_health", "h"), join, where),
            values + [args.limit])
    if not args.csv and all(row[-1] in ("all", "") for row in rows):
        rows, headers = [row[:-1] for row in rows], headers[:-1]
    show(rows, headers, args.csv,
         "pct = confirmed share of the jobs classified; the number [health]"
         " max_confirmed_share bounds, per partition.\n  dark = GPUs drawing ~no power"
         " (not idle, unmeasured) of the gpus that reported power; blank for a run\n"
         "  recorded before GPUs were counted. healthy '?' means the gate never judged it.")


COMMANDS = {
    "offenders": cmd_offenders, "latest": cmd_latest, "job": cmd_job,
    "users": cmd_users, "partitions": cmd_partitions, "hist": cmd_hist,
    "actions": cmd_actions, "health": cmd_health,
    "pending-notices": cmd_pending_notices,
}


def cmd_sql(db, args) -> None:
    rows, headers = query(db, args.statement)
    show(rows, headers, args.csv)


@dataclasses.dataclass
class QueryArgs:
    command: str = ""
    db: str = ""
    csv: bool = False
    terms: list[str] = dataclasses.field(default_factory=list)
    run: list[str] | None = None
    job: list[str] | None = None
    partition: str = ""
    user: str = ""
    min: bool = False
    metric: bool = False
    actions: bool = False
    full: bool = False
    pending: bool = False
    confirmed: bool = False
    classes: str = ""
    class_counts: bool = False
    min_strikes: int = 2
    since: str = ""
    until: str = ""
    start: str = ""
    jobids: bool = False
    limit: int = 100
    runs: list[str] = dataclasses.field(default_factory=list)
    jobid: str = ""
    statement: str = ""
    status: str = ""
    action: str = ""
    by_user: bool = False
    unhealthy: bool = False
    round: bool = False
    checks: bool = False
    timezone: str = ""


QUERY_TIMEOUT = 60.0

TIMEOUT_ENV = "SGPU_QUERY_TIMEOUT"


def _timeout() -> float:
    try:
        value = float(os.environ.get(TIMEOUT_ENV) or QUERY_TIMEOUT)
    except ValueError:
        return QUERY_TIMEOUT
    return value if math.isfinite(value) and value >= 0 else QUERY_TIMEOUT


def _locations(args: "QueryArgs") -> tuple[str, ...]:
    if args.db:
        return (args.db,)
    return settings.layout().reads


def run_question(args: "QueryArgs") -> int:
    from .. import _bounded

    window(args)
    if args.start:
        start_bound(args.start)
        if args.command == "actions" and len(commas(args.job)) != 1:
            raise settings.ConfigError("--start picks one job of a job ID, so it needs exactly one --job ID")
    wanted_classes(args.classes)
    locations = _locations(args)
    refused = []
    for path in locations:
        client = _bounded.Client("sgpu.sweep.query_worker", timeout=_timeout())
        try:
            ok, value = client.ask("answer", dataclasses.replace(args, db=path))
            if not ok:
                refused.append((path, value))
                continue
            code, out, err = value
            if out:
                sys.stdout.write(out)
            if err:
                sys.stderr.write(err)
            if len(locations) > 1:
                print("query: served from %s%s"
                      % (path, "" if not refused else
                         " (after %d location(s) that could not answer)" % len(refused)),
                      file=sys.stderr)
            return code
        finally:
            client.close()

    print("query: no store answered. Tried, in order:", file=sys.stderr)
    for path, complaint in refused:
        print("  %s; %s" % (path, complaint), file=sys.stderr)
    print("  The files are on shared filesystems; a stalled mount reads as a hang, so each "
          "wait is bounded at %gs (%s overrides it). Nothing was read and nothing changed."
          % (_timeout(), TIMEOUT_ENV), file=sys.stderr)
    return 1


class StaleRead(Exception):
    """A stale replica read that can be retried on a new connection."""


def answer_here(args: "QueryArgs", *, last: bool = True) -> int:
    try:
        set_display_zone(settings.query_zone(flag=args.timezone))
    except settings.ConfigError as exc:
        print("query: %s" % exc, file=sys.stderr)
        return 2
    db = connect(args.db or _default_db())
    try:
        (COMMANDS.get(args.command) or cmd_sql)(db, args)
    except settings.ConfigError as exc:
        print("query: %s" % exc, file=sys.stderr)
        return 2
    except sqlite3.Error as exc:
        if not last and _cliutil.stale_read(exc):
            raise StaleRead(str(exc)) from exc
        print("query: %s" % exc, file=sys.stderr)
        return 1
    finally:
        db.close()
    return 0


def main(argv=None) -> int:
    from sgpu.sweep import cli
    return cli.invoke(argv, command="query")
