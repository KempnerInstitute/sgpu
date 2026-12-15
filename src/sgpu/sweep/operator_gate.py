import dataclasses
import grp
import os
import pwd
import subprocess

from . import settings

NOT_OPERATOR = 77

LEVELS: tuple[str, ...] = ("Operator", "Administrator")

OPEN_COMMANDS: tuple[tuple[str, str], ...] = (
    ("sgpu sweep query", "read the store back"),
    ("sgpu sweep config", "what this clone's settings resolve to"),
    ("sgpu sweep preflight", "whether this node can measure anything"),
)


@dataclasses.dataclass(frozen=True)
class OperatorSettings:
    users: list[str] = dataclasses.field(default_factory=list)
    groups: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass(frozen=True)
class Verdict:
    ok: bool
    user: str
    level: str = ""
    problem: str = ""
    how: str = ""


class NotOperator(Exception):
    def __init__(self, verdict: Verdict, step: str):
        self.verdict = verdict
        self.step = step
        super().__init__("%s is operator-only" % step)

    def message(self) -> str:
        return refusal(self.verdict, self.step)


def whoami() -> str:
    return pwd.getpwuid(os.geteuid()).pw_name


def _sacctmgr(user: str, timeout: float = 5.0) -> str:
    proc = subprocess.run(
        ["sacctmgr", "-nP", "show", "user", user, "format=User,AdminLevel"],
        capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(
            proc.returncode, "sacctmgr", proc.stdout, proc.stderr)
    return proc.stdout


def admin_level(user: str, timeout: float = 5.0) -> tuple[str, str]:
    try:
        raw = _sacctmgr(user, timeout)
    except FileNotFoundError:
        return "", "sacctmgr is not on PATH"
    except subprocess.TimeoutExpired:
        return "", "sacctmgr did not answer within %gs" % timeout
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "").strip().splitlines()
        return "", "sacctmgr failed: %s" % (detail[0] if detail else "exit %s" % exc.returncode)
    except OSError as exc:
        return "", "sacctmgr could not be run: %s" % exc

    for line in raw.splitlines():
        fields = line.split("|")
        if len(fields) >= 2 and fields[0].strip() == user:
            return fields[1].strip(), ""
    return "None", ""


def _unix_groups(user: str) -> set[str]:
    try:
        entry = pwd.getpwnam(user)
    except KeyError:
        return set()
    names = set()
    for gid in os.getgrouplist(user, entry.pw_gid):
        try:
            names.add(grp.getgrgid(gid).gr_name)
        except KeyError:
            continue
    return names


def allowlisted(user: str, table: dict | None = None) -> str:
    configured = settings.section(
        settings.config() if table is None else table, "operator", OperatorSettings)
    if user in configured.users:
        return "[operator] users"
    shared = _unix_groups(user) & set(configured.groups)
    if shared:
        return "[operator] groups: %s" % ", ".join(sorted(shared))
    return ""


def is_operator(user: str | None = None, table: dict | None = None) -> Verdict:
    user = whoami() if user is None else user
    if os.geteuid() == 0:
        return Verdict(True, user, how="running as root")
    level, problem = admin_level(user)
    if level in LEVELS:
        return Verdict(True, user, level=level, how="Slurm AdminLevel %s" % level)
    how = allowlisted(user, table)
    if how:
        return Verdict(True, user, level=level, problem=problem, how=how)
    return Verdict(False, user, level=level, problem=problem)


def require(step: str, user: str | None = None, table: dict | None = None) -> None:
    verdict = is_operator(user, table)
    if not verdict.ok:
        raise NotOperator(verdict, step)


def refusal(verdict: Verdict, step: str) -> str:
    if verdict.problem:
        head = ("%s is an operator-only command, and whether you are a Slurm\n"
                "       operator could not be determined." % step)
        level = "unknown; %s" % verdict.problem
        why = ("  Refusing rather than assuming: a check that could not run is not a check\n"
               "  that passed. If this host has no Slurm client tools, name the accounts\n"
               "  that may run rounds under [operator] in sweep.toml.")
    else:
        head = "%s is an operator-only command, and you are not a Slurm operator." % step
        level = "%s   (sacctmgr show user %s)" % (verdict.level or "none", verdict.user)
        why = ("  This command cancels other people's jobs, writes a store other rounds\n"
               "  read, and mails the owners. There is no safe subset of it to attempt as\n"
               "  you, so nothing was tried.")
    lines = [
        "sweep: %s" % head,
        "",
        "    you           %s" % verdict.user,
        "    AdminLevel    %s" % level,
        "    accepted      AdminLevel %s, or a name in" % " or ".join(LEVELS),
        "                  [operator] users / groups of sweep.toml",
        "",
        why,
        "",
    ]
    for index, (command, blurb) in enumerate(OPEN_COMMANDS):
        lines.append("  %s%-22s %s" % ("Open to you:  " if index == 0 else " " * 14,
                                       command, blurb))
    lines.append("sweep: nothing was run.")
    return "\n".join(lines)


def describe() -> str:
    verdict = is_operator()
    if verdict.ok:
        return "operator   : yes (%s)" % verdict.how
    if verdict.problem:
        return "operator   : unknown (%s); the acting steps will refuse" % verdict.problem
    return "operator   : no (AdminLevel %s); the acting steps will refuse" % (
        verdict.level or "none")
