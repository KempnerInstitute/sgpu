import os
import sys
from collections.abc import Callable, Mapping, Sequence

SCOPE: dict[str, str] = {
    "JOBSCOPE_CONFIG":   "SGPU_SCOPE_CONFIG",
    "JOBSCOPE_PROM_URL": "SGPU_SCOPE_PROM_URL",
}

SWEEP: dict[str, str] = {
    "JOBSWEEP_BASE":               "SGPU_SWEEP_BASE",
    "JOBSWEEP_CMD":                "SGPU_CMD",
    "JOBSWEEP_CONFIG":             "SGPU_SWEEP_CONFIG",
    "JOBSWEEP_DB":                 "SGPU_SWEEP_DB",
    "JOBSWEEP_LOAD_TIMEOUT":       "SGPU_SWEEP_LOAD_TIMEOUT",
    "JOBSWEEP_MAIL_DOMAIN":        "SGPU_SWEEP_MAIL_DOMAIN",
    "JOBSWEEP_MAIL_FROM":          "SGPU_SWEEP_MAIL_FROM",
    "JOBSWEEP_MAIL_REDIRECT":      "SGPU_SWEEP_MAIL_TEST_EMAIL",
    "JOBSWEEP_MAIL_TEMPLATE":      "SGPU_SWEEP_MAIL_TEMPLATE",
    "JOBSWEEP_MAIL_TRANSPORT":     "SGPU_SWEEP_MAIL_TRANSPORT",
    "JOBSWEEP_MAX_KILLS":          "SGPU_SWEEP_MAX_KILLS",
    "JOBSWEEP_NEVER_KILL":         "SGPU_SWEEP_NEVER_KILL",
    "JOBSWEEP_NOLOCK":             "SGPU_SWEEP_NOLOCK",
    "JOBSWEEP_O365_CLIENT_ID":     "SGPU_SWEEP_O365_CLIENT_ID",
    "JOBSWEEP_O365_CLIENT_SECRET": "SGPU_SWEEP_O365_CLIENT_SECRET",
    "JOBSWEEP_O365_CREDENTIALS":   "SGPU_SWEEP_O365_CREDENTIALS",
    "JOBSWEEP_O365_TENANT_ID":     "SGPU_SWEEP_O365_TENANT_ID",
    "JOBSWEEP_RECIPIENTS":         "SGPU_SWEEP_RECIPIENTS",
    "JOBSWEEP_ROOT":               "SGPU_ROOT",
    "JOBSWEEP_SENDMAIL":           "SGPU_SWEEP_SENDMAIL",
    "JOBSWEEP_SINCE":              "SGPU_SWEEP_SINCE",
}

VIEW: dict[str, str] = {
    "GPUVIZ_ACCOUNT":     "SGPU_VIEW_ACCOUNT",
    "GPUVIZ_ALL_METRICS": "SGPU_VIEW_ALL_METRICS",
    "GPUVIZ_ALL_USERS":   "SGPU_VIEW_ALL_USERS",
    "GPUVIZ_CONFIG":      "SGPU_VIEW_CONFIG",
    "GPUVIZ_MIN_ELAPSED": "SGPU_VIEW_MIN_ELAPSED",
    "GPUVIZ_PARTITION":   "SGPU_VIEW_PARTITION",
    "GPUVIZ_STEP":        "SGPU_VIEW_STEP",
    "GPUVIZ_USER":        "SGPU_VIEW_USER",
    "GPUVIZ_WINDOW":      "SGPU_VIEW_WINDOW",
}

TABLES: dict[str, dict[str, str]] = {"SCOPE": SCOPE, "SWEEP": SWEEP, "VIEW": VIEW}


def stale(table: Mapping[str, str],
          env: Mapping[str, str] | None = None) -> list[tuple[str, str]]:
    env = os.environ if env is None else env
    return [(old, new) for old, new in sorted(table.items())
            if env.get(old) and not env.get(new)]


def message(tool: str, pairs: Sequence[tuple[str, str]]) -> str:
    width = max(len(old) for old, _ in pairs)
    lines = ["%s: these environment variables were renamed and are no longer read:" % tool]
    lines += ["    %-*s  ->  %s" % (width, old, new) for old, new in pairs]
    lines.append("%s: rename them. Refusing to run rather than fall back to defaults you"
                 " did not choose." % tool)
    return "\n".join(lines)


def refuse_if_stale(tool: str, table: Mapping[str, str],
                    env: Mapping[str, str] | None = None) -> str | None:
    pairs = stale(table, env)
    return message(tool, pairs) if pairs else None


def stale_files(pairs: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    if any(os.path.isfile(new) for _, new in pairs):
        return []
    return [(old, new) for old, new in pairs if os.path.isfile(old)]


def message_files(tool: str, pairs: Sequence[tuple[str, str]]) -> str:
    width = max(len(old) for old, _ in pairs)
    lines = ["%s: this configuration file was renamed and is no longer read:" % tool]
    lines += ["    %-*s  ->  %s" % (width, old, new) for old, new in pairs]
    lines.append("%s: rename it. Refusing to run rather than fall back to defaults you did"
                 " not choose." % tool)
    return "\n".join(lines)


ASKS_FOR_HELP = ("-h", "--help", "--help-all", "-V", "--version")


def names_a_config(prefix: str, argv: Sequence[str]) -> bool:
    if os.environ.get("SGPU_%s_CONFIG" % prefix):
        return True
    return any(a.startswith("-c") or a == "--config" or a.startswith("--config=") for a in argv)


def refuse_stale(tool: str, prefix: str, argv: Sequence[str],
                 file_pairs: Callable[[], Sequence[tuple[str, str]]]) -> int:
    if any(a in ASKS_FOR_HELP for a in argv):
        return 0
    complaint = refuse_if_stale(tool, TABLES[prefix])
    if complaint is None and not names_a_config(prefix, argv):
        pairs = stale_files([(str(o), str(n)) for o, n in file_pairs()])
        complaint = message_files(tool, pairs) if pairs else None
    if complaint is None:
        return 0
    print(complaint, file=sys.stderr)
    return 2
