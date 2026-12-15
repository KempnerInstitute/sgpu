"""What this clone's configuration resolved to, and the parts a shell script has to read.

    sgpu sweep config                 every setting, resolved, and where it came from
    sgpu sweep config defaults        the built-in defaults, ignoring any config file
    sgpu sweep config path output     one resolved, absolute path, for `$(...)` in a shell

The report is driven by the dataclasses in :mod:`settings` and the step modules, so a setting
added there appears here without anybody remembering to add it; the same reason
``decision.ACTION_COLUMNS`` is derived rather than listed. A report that has to be kept in step
by hand is a report that quietly stops describing the thing.

This is sgpu sweep's half. The Prometheus endpoint, the metric catalog and the grading
thresholds belong to sgpu scope and are configured in its config; ``sgpu sweep preflight`` prints
those, and ``sgpu scope config`` prints them in full.

And nothing here describes a Slurm job. What to ask the scheduler for lives in
``bin/sweep/submit.sh``, which is the only thing that talks to ``sbatch``; there is no ``[slurm]``
section to render. ``path`` remains because a path is sgpu sweep's own business either way;
the log has to go somewhere with the rest of the output, and a shell cannot work that out from
``[paths]`` by itself. It prints one line and nothing else, so ``$( )`` captures it whole.
"""

import dataclasses
import os
import sys
from collections.abc import Sequence
from typing import TextIO

from sgpu import _cliutil
from sgpu.scope import config as jconfig
from sgpu.scope.errors import ScopeError

from . import email_user, health_gate, kill_jobs, oauth_mail, operator_gate, settings, vocabulary

SECTIONS: tuple[tuple[str, type], ...] = (
    ("query", settings.QuerySettings),
    ("paths", settings.PathSettings),
    ("store", settings.StoreSettings),
    ("kill", kill_jobs.KillSettings),
    ("health", health_gate.HealthBounds),
    ("mail", email_user.MailSettings),
    ("operator", operator_gate.OperatorSettings),
)

NOTES: dict[tuple[str, str], str] = {
    ("query", "timezone"): "this machine's own zone (the store stays UTC either way)",
    ("paths", "db"): "idle.sqlite3 under the output",
    ("store", "nolock"): "decided from the store's own filesystem",
    ("health", "max_evidence_age"): "the window each sweep judged",
    ("mail", "domain"): "nobody who is not in recipients_file",
    ("kill", "only"): "nothing may be canceled: an empty or unset kill allowlist permits nothing",
    ("kill", "never"): "nothing is spared beyond never_kill",
    ("kill", "gres_in_minor_order"): "no node: a job is canceled only where it holds every GPU",
    ("mail", "only"): "everybody with an address: an empty mail allowlist restricts nothing",
    ("mail", "never"): "nobody is excluded",
    ("mail", "unknown_recipients"): "not written down; the store records each one anyway",
    ("mail", "recipients_file"): "no addresses at all",
    ("kill", "run"): "this round's own sweep, or each partition's last artifact",
    ("mail", "run"): "the standing question, bounded by `since`",
    ("mail", "notify"): "decided; a kill was decided about it, planned or done",
    ("mail", "oauth_credentials"): "the environment alone, or transport oauth cannot send",
    ("mail", "oauth_token_cache"): "no token is written to disk; each process asks for its own",
    ("mail", "template"): "sgpu sweep's own wording",
    ("mail", "template_metrics"): ("CPU%, GPU%, SM_ACT%, TENSOR%; a chosen set, narrowed "
                                   "to what the jobs carry"),
    ("operator", "users"): "Slurm's own AdminLevel alone decides",
    ("operator", "groups"): "Slurm's own AdminLevel alone decides",
}

OVERRIDES: tuple[tuple[str, str], ...] = (
    ("SGPU_SWEEP_BASE", "[paths] base"),
    ("SGPU_SWEEP_DB", "[paths] db"),
    ("SGPU_SWEEP_DB_REPLICAS", "[paths] db_replicas"),
    (settings.NOLOCK_ENV, "[store] nolock"),
    ("SGPU_SWEEP_LOAD_TIMEOUT", "[store] load_timeout"),
    ("SGPU_SWEEP_NEVER_KILL", "[kill] never_kill"),
    ("SGPU_SWEEP_MAX_KILLS", "[kill] max_kills"),
    ("SGPU_SWEEP_KILL_LABELS", "[kill] labels"),
    ("SGPU_SWEEP_RECIPIENTS", "[mail] recipients_file"),
    ("SGPU_SWEEP_MAIL_DOMAIN", "[mail] domain"),
    ("SGPU_SWEEP_MAIL_FROM", "[mail] from_address"),
    ("SGPU_SWEEP_SENDMAIL", "[mail] sendmail"),
    (email_user.TEST_EMAIL_ENV, "[mail] test_email"),
    (email_user.COPY_ENV, "[mail] copy_email"),
    (email_user.UNKNOWN_ENV, "[mail] unknown_recipients"),
    ("SGPU_SWEEP_SINCE", "[mail] since"),
    ("SGPU_SWEEP_RUN", "[kill] run / [mail] run; which observations a stage acts on"),
    ("SGPU_SWEEP_NOTIFY", "[mail] notify; what the notices are about"),
    (email_user.TRANSPORT_ENV, "[mail] transport"),
    (email_user.CREDENTIALS_ENV, "[mail] oauth_credentials"),
    (email_user.CACHE_ENV, "[mail] oauth_token_cache"),
    (email_user.REPLY_TO_ENV, "[mail] reply_to"),
    (email_user.TEMPLATE_ENV, "[mail] template"),
    (email_user.HTML_TEMPLATE_ENV, "[mail] html_template"),
    (oauth_mail.TENANT_ENV, "the OAuth tenant, over the credentials file"),
    (oauth_mail.CLIENT_ENV, "the OAuth client id, over the credentials file"),
    (oauth_mail.SECRET_ENV, "the OAuth client secret, over the credentials file"),
)


SECRETS: frozenset[str] = frozenset({oauth_mail.SECRET_ENV})


def _shown(name: str) -> str:
    return "***" if name in SECRETS else _cliutil.redact_value(os.environ[name])


def _value(value) -> str:
    """``value`` as the report prints it, with the credential of any URL in it masked."""
    if value is None:
        return "<unset>"
    if dataclasses.is_dataclass(value):
        said = ", ".join("%s=%s" % (f.name, _value(getattr(value, f.name)))
                         for f in dataclasses.fields(value) if getattr(value, f.name))
        return said or "<none>"
    if isinstance(value, (list, tuple)):
        return ", ".join(_cliutil.redact_value(v) for v in value) if value else "<none>"
    if value == "":
        return "<empty>"
    return _cliutil.redact_value(value)


def _section(name: str, cls: type, table: dict, out) -> None:
    """``[name]`` resolved and printed. For a section read per partition, [kill] and [health],
    each ``[name.PARTITION]`` table is checked first, as the stage that reads it checks it, so
    one that stage would refuse is refused here with the same words."""
    resolved = settings.section(table, name, cls)
    if name in settings.PER_PARTITION:
        settings.every_section(table, name, cls)
    given = {k for k, v in settings.table_of(table, name).items() if not isinstance(v, dict)}
    width = max(len(f.name) for f in dataclasses.fields(cls))
    print("[%s]" % name, file=out)
    for field in dataclasses.fields(cls):
        note = NOTES.get((name, field.name), "")
        shown = _value(getattr(resolved, field.name))
        unset = shown in ("<unset>", "<empty>", "<none>")
        print("  %s %-*s  %s%s"
              % ("*" if field.name in given else " ", width, field.name, shown,
                 "   -> %s" % note if note and unset else ""), file=out)
    nested = set(settings._nested(cls))
    for key, sub in sorted(settings.table_of(table, name).items()):
        if isinstance(sub, dict) and key not in nested:
            said = ", ".join("%s=%s" % (_cliutil.redact_value(k), _cliutil.redact_value(v))
                             for k, v in sorted(sub.items()))
            print("  * [%s.%s]  %s" % (name, _cliutil.redact_value(key), said), file=out)


def _sweep_section(table: dict, out) -> None:
    """Reads only the table it is given: config() would show this site's partitions as defaults.

    The table is checked as a sweep checks it, so a value a sweep would refuse is refused here
    too, with the same words, and never printed as if it were in force.
    """
    from . import sweep
    try:
        sweep.settings_of(table)
    except ScopeError as exc:
        raise settings.ConfigError(str(exc)) from exc
    given = settings.table_of(table, "sweep")
    print("[sweep]", file=out)
    print("  %s partitions   %s"
          % ("*" if "partitions" in given else " ",
             _value(settings.partitions(table=table))), file=out)
    for key, fallback in (("window", "sgpu scope's [defaults] verdict_window"),
                          ("min_elapsed", "30m"),
                          ("min_idle", "the window"),
                          ("idle_gpus", '"all"'),
                          ("cpu_jobs", "false"),
                          ("cpu_idle_count", "1"),
                          ("workers", "$SLURM_CPUS_PER_TASK, then sgpu scope's default")):
        value = given.get(key)
        note = "" if value else "   -> %s" % fallback
        if key in ("cpu_jobs", "cpu_idle_count") and key in given:
            note = ""
        if key == "min_elapsed":
            raised = _floor_note(given, value)
            note = raised if raised else note
        print("  %s %-12s  %s%s"
              % ("*" if key in given else " ", key, _value(value), note), file=out)
    _class_table(table, out)


def _class_table(table: dict, out: TextIO) -> None:
    given = settings.table_of(table, "mail").get("notify")
    kill = settings.section(table, "kill", kill_jobs.KillSettings)
    partitions = settings.every_section(table, "kill", kill_jobs.KillSettings)
    notify = [given] if isinstance(given, str) else given if isinstance(given, list) else []
    labels = kill.labels or [vocabulary.WASTEFUL]
    print("classes:", file=out)
    print("  %-12s  %-4s  %-7s  %s" % ("class", "kind", "warning", "cancel"), file=out)
    for label, kind in vocabulary.CLASSES:
        wasteful = label in vocabulary.LABEL_KIND
        warning = "yes" if wasteful and label in notify else "no"
        cancel = "no"
        if wasteful and label in labels:
            cancel = "yes"
            excluded = [_cliutil.redact_value(part) for part, resolved in sorted(partitions.items())
                        if part and label not in (resolved.labels or [vocabulary.WASTEFUL])]
            if excluded:
                cancel += ", not in " + ", ".join(excluded)
        print("  %-12s  %-4s  %-7s  %s" % (label, kind, warning, cancel), file=out)


def _floor_note(given: dict, value) -> str:
    """``"-> the WINDOW window"`` when the window is the floor actually applied."""
    window = given.get("window")
    if not window:
        return ""
    try:
        floor = jconfig.parse_duration(value) if value else jconfig.parse_duration("30m")
        asked = jconfig.parse_duration(window)
    except ScopeError:
        return ""
    return ("   -> raised to the %s window" % _cliutil.redact_value(window)
            if asked > floor else "")


def show(table: dict | None = None, out=None) -> int:
    """``table={}`` renders the built-in defaults; ``table=None`` renders the live config.

    Every path printed, the file in use and the output paths included, has the user and
    password of any URL in it masked, as each value has.
    """
    out = sys.stdout if out is None else out
    live = table is None
    table = settings.config() if live else table
    layout = settings.layout(table)
    shown = _cliutil.redact_value

    if not live:
        print("config     : <none: built-in defaults>", file=out)
    elif settings.find_config():
        print("config     : %s" % shown(settings.find_config()), file=out)
    else:
        print("config     : <none found: using built-in defaults>", file=out)
        for index, candidate in enumerate(settings.config_search_paths()):
            print("             %s %s" % ("looked in:" if index == 0 else "          ",
                                          shown(candidate)), file=out)
        print("             or point $%s at one" % settings.CONFIG_ENV, file=out)
    if live:
        health = settings.find_health_config()
        print("health gate: %s" % (shown(health) if health
                                   else "<none: [health] of the config above>"), file=out)
    print("output     : %s" % shown(layout.base), file=out)
    print("store      : %s%s"
          % (shown(layout.db), "   (--nolock: this mount cannot lock)"
             if live and settings.needs_nolock(layout.db) else ""), file=out)
    print("actions    : %s" % shown(layout.actions), file=out)
    print("notices    : %s" % shown(layout.notices), file=out)
    print(file=out)
    if live:
        print("* = set in the config file; the rest are built-in defaults", file=out)
        print(file=out)

    _sweep_section(table, out)
    for name, cls in SECTIONS:
        _section(name, cls, settings.health_config() if live and name == "health" else table, out)

    overrides = [(n, w) for n, w in OVERRIDES if os.environ.get(n)]
    if overrides:
        print(file=out)
        print("environment, which beats the file:", file=out)
        for name, what in overrides:
            print("  %s=%s   -> %s" % (name, _shown(name), what), file=out)
    return 0


def _defaults(argv: Sequence[str]) -> int:
    return show(table={})


def _resolved(argv: Sequence[str]) -> int:
    return show()


PATHS: tuple[str, ...] = ("output", "store", "replicas", "actions", "notices")


def _path(argv: Sequence[str]) -> int:
    """One resolved, absolute path and nothing else, so ``$(sgpu sweep config path output)`` works.

    Its own command rather than a line grepped out of the report: a shell that parses a
    human-readable table is a shell that breaks the next time a column is widened. Absolute,
    because ``bin/sweep/env.sh`` hands the answer back as ``$SGPU_SWEEP_DB``, and a relative
    store path read from there resolves against the base a second time.

    A path that holds the user and password of a URL is refused, not printed: masked, it
    would name another file.
    """
    layout = settings.layout()
    known = {"output": (layout.base,), "store": (layout.db,), "replicas": layout.replicas,
             "actions": (layout.actions,), "notices": (layout.notices,)}
    if len(argv) != 1 or argv[0] not in known:
        print("usage: sgpu sweep config path {%s}" % "|".join(PATHS), file=sys.stderr)
        return 2
    paths = [os.path.abspath(path) for path in known[argv[0]]]
    carried = [path for path in paths if _cliutil.redact_value(path) != path]
    if carried:
        raise settings.ConfigError(
            "the %s path %s holds the user and password of a URL, so it is not printed. A "
            "path must not carry a credential." % (argv[0], _cliutil.redact_value(carried[0])))
    print(settings.REPLICA_SEP.join(paths))
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = {"show": _resolved, "defaults": _defaults, "path": _path}
    if not argv:
        return _resolved(argv)
    if argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0
    if argv[0] in commands:
        return commands[argv[0]](argv[1:]) or 0
    print("usage: sgpu sweep config [%s]" % "|".join(commands), file=sys.stderr)
    return 2
