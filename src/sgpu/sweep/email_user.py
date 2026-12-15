import dataclasses
import glob
import json
import os
import re
import shutil
import sqlite3
import string
import subprocess
import sys
import textwrap
from collections.abc import Callable, Sequence
from email.message import EmailMessage
from html import escape

from sgpu import _cliutil
from sgpu.scope.report import format_span

from . import decision, exits, oauth_mail, query, records, settings
from .decision import Decision
from .records import FILE_MODE, Journal, load_toml, stamp, utcnow, write_atomic
from .settings import EXECUTE, TEST
from .vocabulary import (
    CPU_WASTEFUL,
    DECIDED,
    DONE,
    FAILED,
    GPU_WASTEFUL,
    KILLED,
    LABEL_KIND,
    PLANNED,
    SENDING,
    SKIPPED,
    UNKNOWN,
    WARNINGS,
)

RECIPIENTS_ENV = "SGPU_SWEEP_RECIPIENTS"
DOMAIN_ENV = "SGPU_SWEEP_MAIL_DOMAIN"
FROM_ENV = "SGPU_SWEEP_MAIL_FROM"
TEST_EMAIL_ENV = "SGPU_SWEEP_MAIL_TEST_EMAIL"
NO_ADDRESS = "no address for "
HELD = "held by the health gate: "

NO_JUDGMENT = "the store could not say whether the run was judged"

RETIRED_REDIRECT_ENV = "SGPU_SWEEP_MAIL_REDIRECT"
COPY_ENV = "SGPU_SWEEP_MAIL_COPY"
UNKNOWN_ENV = "SGPU_SWEEP_UNKNOWN_RECIPIENTS"
NEVER_ENV = "SGPU_SWEEP_NEVER_MAIL"
SENDMAIL_ENV = "SGPU_SWEEP_SENDMAIL"
REPLY_TO_ENV = "SGPU_SWEEP_MAIL_REPLY_TO"
TEMPLATE_ENV = "SGPU_SWEEP_MAIL_TEMPLATE"
HTML_TEMPLATE_ENV = "SGPU_SWEEP_MAIL_TEMPLATE_HTML"
TRANSPORT_ENV = "SGPU_SWEEP_MAIL_TRANSPORT"
CREDENTIALS_ENV = "SGPU_SWEEP_O365_CREDENTIALS"
CACHE_ENV = "SGPU_SWEEP_O365_TOKEN_CACHE"

DEFAULT_FROM = "sgpu-sweep@localhost"
DEFAULT_SENDMAIL = "/usr/sbin/sendmail"
SENDMAIL_TIMEOUT = 120
EX_TEMPFAIL = 75

OAUTH = "oauth"
SENDMAIL = "sendmail"
TRANSPORTS = (OAUTH, SENDMAIL)
DEFAULT_TRANSPORT = OAUTH

CONTAINER_ENVS = ("APPTAINER_CONTAINER",)


@dataclasses.dataclass
class MailSettings:
    recipients_file: str = ""
    domain: str = ""
    from_address: str = DEFAULT_FROM
    transport: str = DEFAULT_TRANSPORT
    sendmail: str = DEFAULT_SENDMAIL
    oauth_credentials: str = ""
    oauth_token_cache: str = ""
    reply_to: str = ""
    template: str = ""
    html_template: str = ""
    template_metrics: list[str] = dataclasses.field(default_factory=list)
    test_email: str = ""
    copy_email: str = ""
    only: settings.Selector = dataclasses.field(default_factory=settings.Selector)
    never: settings.Selector = dataclasses.field(default_factory=settings.Selector)
    unknown_recipients: str = ""
    since: str = "24h"
    run: str = ""
    notify: str | list[str] = DECIDED

    def __post_init__(self) -> None:
        for field in dataclasses.fields(self):
            if field.type is str:
                settings.text(field.name, getattr(self, field.name))
        words = self.notify if isinstance(self.notify, list) else [self.notify]
        for word in words:
            settings.text("notify", word)


_MAIL: tuple[dict | None, MailSettings | None] = (None, None)


def mail_settings() -> MailSettings:
    global _MAIL
    table = settings.config()
    if _MAIL[0] is not table:
        _MAIL = (table, settings.section(table, "mail", MailSettings))
    return _MAIL[1]


def transport() -> str:
    chosen = str(settings.pick(None, TRANSPORT_ENV, mail_settings().transport,
                               DEFAULT_TRANSPORT)).strip().lower()
    if chosen not in TRANSPORTS:
        raise settings.ConfigError(
            "[mail] transport does not know %s. Valid transports: %s"
            % (_cliutil.shown(chosen), ", ".join(TRANSPORTS)))
    return chosen


def sender() -> str:
    return settings.pick(None, FROM_ENV, mail_settings().from_address, DEFAULT_FROM)


def oauth_credentials_path(flag: str | None = None) -> str:
    configured = settings.beside_config(mail_settings().oauth_credentials)
    return settings.pick(flag, CREDENTIALS_ENV, configured, "")


def oauth_cache_path() -> str:
    configured = settings.beside_config(mail_settings().oauth_token_cache)
    return settings.pick(None, CACHE_ENV, configured, "")


def check_audience(mode: str) -> str:
    retired = os.environ.get(RETIRED_REDIRECT_ENV, "")
    if retired:
        raise settings.ConfigError(
            "$%s is set to %s and nothing reads it any more; it became [mail] test_email "
            "($%s). Left alone, --email execute would write to the users themselves, which "
            "is what you exported it to prevent. Export the new name (or set the key) and "
            "unset this one." % (RETIRED_REDIRECT_ENV, retired, TEST_EMAIL_ENV))
    elsewhere = redirect_to()
    if mode == TEST and not elsewhere:
        raise settings.ConfigError(
            "--email test needs [mail] test_email to name an address. Sending every notice to "
            "one mailbox instead of to the users is the whole of what test mode does; "
            "without it there is nothing for `test` to mean. Set the key (or "
            "$SGPU_SWEEP_MAIL_TEST_EMAIL), or use --email execute to write to the users.")
    if mode == EXECUTE and elsewhere:
        raise settings.ConfigError(
            "[mail] test_email is set to %s, so --email execute would not reach a single one "
            "of the users it is composing for. Use `--email test` to send there on purpose, "
            "or clear the key in %s to go live."
            % (elsewhere, settings.find_config() or "the config"))
    return elsewhere if mode == TEST else ""


def transport_problem() -> str:
    if transport() == SENDMAIL:
        return _sendmail_problem()
    if transport() != OAUTH:
        return ""
    try:
        oauth_mail.check_ready(oauth_credentials_path(), sender())
    except settings.ConfigError as exc:
        return str(exc)
    return ""


def _sendmail_problem() -> str:
    """Inside a container a missing program means no mail at all; a host reports it per send."""
    image = next((os.environ[name] for name in CONTAINER_ENVS if os.environ.get(name)), "")
    binary = settings.pick(None, SENDMAIL_ENV, mail_settings().sendmail, DEFAULT_SENDMAIL)
    if not image or shutil.which(binary):
        return ""
    return ("the sendmail transport runs %s, which the container %s does not have: the sgpu "
            "image carries no mail transfer agent. Use transport = \"oauth\" in [mail] for "
            "rounds run in the container, or bind a sendmail-compatible program in with "
            "SGPU_CONTAINER_BINDS and name it in [mail] sendmail." % (binary, image))


def send(message: EmailMessage, execute: bool = False) -> tuple[str, str]:
    if not execute:
        return PLANNED, ""
    if transport() == SENDMAIL:
        return _send_sendmail(message)
    return _send_oauth(message)


def _send_sendmail(message: EmailMessage) -> tuple[str, str]:
    """``done`` on exit 0, ``unknown`` when sendmail may have queued the message, else ``failed``.

    It may have queued the message when it did not finish in time, when it was stopped before it
    answered (see :func:`exits.stopped`), and when it exits EX_TEMPFAIL (75): sendmail returns
    that for a message it could not send at once but queued, though another program in its
    place may return it for a message it did not take. Any other exit status, and a program that
    could not be started, says that it did not take the message.
    """
    binary = settings.pick(None, SENDMAIL_ENV, mail_settings().sendmail,
                               DEFAULT_SENDMAIL)
    try:
        proc = subprocess.run([binary, "-t", "-oi"], input=message.as_bytes(),
                              capture_output=True, timeout=SENDMAIL_TIMEOUT)
    except subprocess.TimeoutExpired:
        return UNKNOWN, ("%s did not finish within %ds, so it may have queued the message"
                         % (binary, SENDMAIL_TIMEOUT))
    except (OSError, subprocess.SubprocessError) as exc:
        return FAILED, "%s could not be run: %s" % (binary, exc)
    if proc.returncode == 0:
        return DONE, ""
    how = exits.stopped(proc.returncode)
    if how:
        return UNKNOWN, "%s %s, so it may have queued the message" % (binary, how)
    if proc.returncode == EX_TEMPFAIL:
        return UNKNOWN, ("%s exited %d, which sendmail returns for a message it could not send "
                         "at once but queued, so it may still be delivered"
                         % (binary, EX_TEMPFAIL))
    detail = " ".join((proc.stderr or proc.stdout or b"").decode("utf-8", "replace").split())
    return FAILED, detail or "%s exited %d" % (binary, proc.returncode)


def report_transport() -> int:
    chosen = transport()
    print("transport  : %s" % chosen)
    if chosen == OAUTH:
        ok, lines = oauth_mail.probe(oauth_credentials_path(), sender(),
                                     oauth_cache_path())
        for line in lines:
            print(line)
        return 0 if ok else 1
    binary = settings.pick(None, SENDMAIL_ENV, mail_settings().sendmail, DEFAULT_SENDMAIL)
    found = os.path.exists(binary)
    print("binary     : %s%s" % (binary, "" if found else ": not found"))
    print("sending as : %s" % sender())
    print("")
    print("Not checked: whether this host's MTA reaches an inbox off the cluster. Nothing")
    print("short of a real send answers that, which is why oauth is the default.")
    return 0 if found else 1


def _send_oauth(message: EmailMessage) -> tuple[str, str]:
    mailbox = sender()
    try:
        creds = oauth_mail.check_ready(oauth_credentials_path(), mailbox)
    except settings.ConfigError as exc:
        return FAILED, str(exc)
    return oauth_mail.deliver(message, mailbox, creds, oauth_cache_path())


def recipients_path(flag: str | None = None) -> str:
    configured = settings.beside_config(mail_settings().recipients_file)
    return settings.pick(flag, RECIPIENTS_ENV, configured, "")


def load_recipients(path: str | None = None) -> dict[str, str]:
    table = load_toml(recipients_path(path))
    return {str(k): str(v) for k, v in table.items() if not isinstance(v, dict)}


def address_for(user: str, recipients: dict[str, str],
                domain: str | None = None) -> str:
    if user in recipients:
        return recipients[user]
    if domain is None:
        domain = settings.pick(None, DOMAIN_ENV, mail_settings().domain, "")
    return "%s@%s" % (user, domain) if domain else ""


REQUIRED_FIELD = "OUTCOME"
_REQUIRED = re.compile(r"\$\{?%s(_BRIEF)?\b" % REQUIRED_FIELD)

_SUBJECT = re.compile(r"\A[ \t]*Subject:[ \t]*(?P<subject>.*?)\r?\n", re.IGNORECASE)

_MARKUP = re.compile(r"<\s*(?:pre|p|br|div|table|span|a|b|i|strong|em)\b[^>]*>",
                     re.IGNORECASE)


def reply_to(flag: str | None = None) -> str:
    return str(settings.pick(flag, REPLY_TO_ENV, mail_settings().reply_to, "")).strip()


def template_path(flag: str | None = None) -> str:
    configured = settings.beside_config(mail_settings().template)
    return settings.pick(flag, TEMPLATE_ENV, configured, "")


def html_template_path(flag: str | None = None) -> str:
    configured = settings.beside_config(mail_settings().html_template)
    chosen = settings.pick(flag, HTML_TEMPLATE_ENV, configured, "")
    if chosen:
        return chosen
    plain = template_path()
    if plain and plain.endswith(".txt"):
        beside = plain[:-len(".txt")] + ".html"
        if os.path.exists(beside):
            return beside
    return ""


def load_html_template(path: str | None = None) -> str | None:
    found = html_template_path(path)
    if not found:
        return None
    if not os.path.exists(found):
        raise settings.ConfigError("no HTML notice template at %s" % found)
    with open(found) as handle:
        text = handle.read()
    if "${JOBS_TABLE}" not in text and "${JOBS}" not in text:
        raise settings.ConfigError(
            "%s uses neither ${JOBS_TABLE} nor ${JOBS}, so a notice from it would name no "
            "job. Put ${JOBS_TABLE} where the metrics belong." % found)
    if not template_path():
        raise settings.ConfigError(
            "%s is configured but [mail] template is not, so the plain half of the notice "
            "would carry the built-in wording and the two halves would disagree. Set "
            "[mail] template to the matching .txt; it also carries the Subject line, "
            "which one message can only have once." % found)
    return text


_UNSET = object()


def load_template(path: str | None = None) -> tuple[str, str] | None:
    found = template_path(path)
    if not found:
        return None
    if not os.path.exists(found):
        raise settings.ConfigError("no notice template at %s" % found)
    with open(found) as handle:
        text = handle.read()
    if not _REQUIRED.search(text):
        raise settings.ConfigError(
            "%s uses neither ${%s} nor ${%s_BRIEF}, so a notice from it could not say "
            "whether the jobs were canceled or only selected. Add one of them where that "
            "sentence belongs."
            % (found, REQUIRED_FIELD, REQUIRED_FIELD))
    text = text.lstrip("\r\n")
    if _MARKUP.search(text):
        print("email-users: %s has HTML in it, and the plain half is not rendered as "
              "markup; a reader sees the tags. Put markup in the .html beside it."
              % found, file=sys.stderr)
    match = _SUBJECT.match(text)
    if not match:
        return "", text
    return match.group("subject").strip(), text[match.end():].lstrip("\r\n")


METRIC_ORDER = ("CPU%", "GPU%", "SM_ACT%", "TENSOR%")

METRIC_HEADINGS = {"MEM%": "GMEM%"}


def metric_columns(entry: dict, configured: Sequence[str] | None = None) -> list[str]:
    if configured is None:
        configured = mail_settings().template_metrics
    if configured:
        return [str(name) for name in configured]
    found = {name for group in entry["partitions"] for job in group["jobs"]
             for name in (job.get("metrics") or {})}
    return [name for name in METRIC_ORDER if name in found]


def _figure(value) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "-"
    return "%.1f" % value


def _cpu_part(entry: dict, source: str) -> bool:
    return source == CPU_WASTEFUL and _measured_only(_cancelled(entry), source)


def _whole(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _cpu_cell(job: dict) -> str:
    idle, allocated = job.get("cpus_idle"), job.get("cpus_alloc")
    if _whole(idle) and _whole(allocated) and allocated > 0:
        return "%s of %s idle" % (idle, allocated)
    return _count(allocated)


def _cpu_span(job: dict) -> list[str]:
    span = job.get("cpu_idle_s")
    return ["CPU use was low for the last %s" % format_span(span)] \
        if _whole(span) and span > 0 else []


def _table(entry: dict, columns: Sequence[str] | None, source: str
           ) -> tuple[list[str], Callable[[dict], list[str]], Callable[[dict], list[str]]]:
    if _cpu_part(entry, source):
        return (["JobID", "CPUs", "CPU%"],
                lambda job: [str(job["jobid"]), _cpu_cell(job),
                             _figure((job.get("metrics") or {}).get("CPU%"))],
                lambda job: _cpu_span(job) + _reasons(job))
    names = metric_columns(entry) if columns is None else list(columns)
    return (["JobID", "GPUs"] + [METRIC_HEADINGS.get(n, n) for n in names],
            lambda job: [str(job["jobid"]), _gpu_cell(job, not _cancelled(entry))]
            + [_figure((job.get("metrics") or {}).get(name)) for name in names],
            _reasons)


def render_jobs(entry: dict, columns: Sequence[str] | None = None, source: str = "") -> str:
    header, cells, notes = _table(entry, columns, source)
    out: list[str] = []
    for group in entry["partitions"]:
        jobs = group["jobs"]
        rows = [cells(job) for job in jobs]
        width = [max(len(row[i]) for row in [header] + rows) for i in range(len(header))]
        def line(cells):
            return "  " + "  ".join(
                cell.ljust(width[i]) if i < 1 else cell.rjust(width[i])
                for i, cell in enumerate(cells)).rstrip()
        out.append(group["partition"] + _account_note(jobs))
        out.append(line(header))
        for job, row in zip(jobs, rows):
            out.append(line(row))
            for sentence in notes(job):
                out.append("      %s" % sentence)
        out.append("")
    return "\n".join(out).rstrip("\n")


def plain_body(message: EmailMessage) -> str:
    part = message.get_body(preferencelist=("plain",))
    return part.get_content() if part is not None else ""


def html_body(message: EmailMessage) -> str:
    part = message.get_body(preferencelist=("html",))
    return part.get_content() if part is not None else ""


_TABLE = ' style="border-collapse:collapse;font-family:monospace;font-size:13px"'
_TH = (' style="text-align:%s;padding:2px 10px 2px 0;'
       'border-bottom:1px solid #999;white-space:nowrap"')
_TD = ' style="text-align:%s;padding:2px 10px 2px 0;white-space:nowrap"'
_REASON = (' style="padding:0 0 6px 0;color:#555;font-family:sans-serif;'
           'font-size:12px"')


def render_jobs_html(entry: dict, columns: Sequence[str] | None = None,
                     source: str = "") -> str:
    """Real tables: padded text/plain columns drift in a proportional font."""
    header, row_cells, notes = _table(entry, columns, source)
    out: list[str] = []
    for group in entry["partitions"]:
        jobs = group["jobs"]
        out.append("<h3 style=\"font-size:14px;margin:16px 0 4px\">%s%s</h3>"
                   % (escape(group["partition"]), escape(_account_note(jobs))))
        out.append("<table%s>" % _TABLE)
        out.append("<tr>%s</tr>" % "".join(
            "<th%s>%s</th>" % (_TH % ("left" if i < 1 else "right"), escape(cell))
            for i, cell in enumerate(header)))
        for job in jobs:
            cells = row_cells(job)
            out.append("<tr>%s</tr>" % "".join(
                "<td%s>%s</td>" % (_TD % ("left" if i < 1 else "right"), escape(cell))
                for i, cell in enumerate(cells)))
            for sentence in notes(job):
                out.append('<tr><td colspan="%d"%s>%s</td></tr>'
                           % (len(header), _REASON, escape(sentence)))
        out.append("</table>")
    return "\n".join(out)


def _count(value) -> str:
    return str(value) if isinstance(value, int) and not isinstance(value, bool) and value else "-"


def _partly_idle(job: dict) -> bool:
    idle = job.get("gpus_idle")
    allocated = job.get("gpus_alloc", job.get("gpus"))
    return (isinstance(idle, int) and isinstance(allocated, int)
            and idle < allocated)


def _gpu_cell(job: dict, partial: bool) -> str:
    if partial and _partly_idle(job):
        return "%s of %s idle" % (job["gpus_idle"], job.get("gpus_alloc", job.get("gpus")))
    return _count(job.get("gpus"))


PARTLY_NOTE = ("A job marked N of M idle uses part of its GPUs: N of its M GPUs were idle "
               "for the whole period.")


def _partly_note(entry: dict) -> str:
    partly = not _cancelled(entry) and any(
        _partly_idle(job) for group in entry["partitions"] for job in group["jobs"])
    return " " + PARTLY_NOTE if partly else ""


def _any_idle(entry: dict) -> bool:
    return not _cancelled(entry) and any(
        job.get("idle_rule") == "any"
        for group in entry["partitions"] for job in group["jobs"])


def _account_note(jobs: Sequence[dict]) -> str:
    accounts = {str(job.get("account", "")) for job in jobs}
    accounts.discard("")
    return "   account: %s" % accounts.pop() if len(accounts) == 1 else ""


_UNIT = re.compile(r"^[^\s:]+(?::\d+)?\s{2,}")


def _reasons(job: dict) -> list[str]:
    summary = str(job.get("summary", ""))
    if not summary:
        return []
    seen: list[str] = []
    for part in summary.split(" | "):
        reason = _UNIT.sub("", part.strip()).strip()
        if reason and reason not in seen:
            seen.append(reason)
    out: list[str] = []
    for reason in seen:
        out.extend(textwrap.wrap(reason, 72, subsequent_indent="  ") or [""])
    return out


def fields(entry: dict, batch: str, source: str = "") -> dict[str, str]:
    jobs = entry["jobs"]
    one = jobs == 1
    cancelled = _cancelled(entry)
    any_idle = _any_idle(entry)
    note = "" if _cpu_part(entry, source) else _partly_note(entry)
    return {
        "USER": entry.get("user", ""),
        "COUNT": str(jobs),
        "JOB_WORD": "job" if one else "jobs",
        "JOBS": render_jobs(entry, source=source),
        "PARTITIONS": ", ".join(group["partition"] for group in entry["partitions"]),
        "BATCH": batch,
        "OUTCOME": textwrap.fill(_outcome(one, cancelled, source, any_idle) + note, 78),
        "OUTCOME_BRIEF": textwrap.fill(
            _outcome_brief(one, cancelled, source, any_idle) + note, 78),
    }


def _measured_only(cancelled: bool, source: str) -> bool:
    return source in WARNINGS and not cancelled


def _outcome(one: bool, cancelled: bool, source: str = "", any_idle: bool = False) -> str:
    if _measured_only(cancelled, source):
        if source == CPU_WASTEFUL:
            return ("This is a measurement, not a decision. Nothing has been canceled and "
                    "nothing is planned: the CPUs allocated to the %s below measured as idle, "
                    "and you are being told so that a wrong reading can be corrected before "
                    "any policy acts on one." % ("job" if one else "jobs"))
        measured = ("%s below %s measured as idle on one GPU or more"
                    % ("job" if one else "jobs", "was" if one else "were")
                    if any_idle and source == GPU_WASTEFUL else
                    "GPUs allocated to the %s below measured as idle; the CPU work was not "
                    "what was judged" % ("job" if one else "jobs")
                    if source == GPU_WASTEFUL else
                    "%s below %s measured as idle"
                    % ("job" if one else "jobs", "was" if one else "were"))
        return ("This is a measurement, not a decision. Nothing has been canceled and "
                "nothing is planned: the %s, and you are being told "
                "so that a wrong reading can be corrected before any policy acts on one."
                % measured)
    if cancelled:
        return ("The %s below %s no longer running. You are welcome to resubmit; if the work "
                "was real and we read it wrongly, please reply and tell us."
                % ("job" if one else "jobs", "is" if one else "are"))
    return ("Nothing has been canceled. This is a dry run of a policy that is not switched "
            "on: no job of yours was touched, and no action is needed from you. It is being "
            "shown so that a wrong reading can be corrected before it costs anybody a job.")


def _outcome_brief(one: bool, cancelled: bool, source: str = "",
                   any_idle: bool = False) -> str:
    """Each sentence opens with whether anything was canceled."""
    word = "job" if one else "jobs"
    if _measured_only(cancelled, source):
        if source == CPU_WASTEFUL:
            return ("Nothing has been canceled. The CPUs held by the %s below measured as "
                    "idle. Reply if that reading is wrong." % word)
        if any_idle and source == GPU_WASTEFUL:
            return ("Nothing has been canceled. Each job below measured as idle on one "
                    "GPU or more. Reply if that reading is wrong.")
        if source == GPU_WASTEFUL:
            return ("Nothing has been canceled. The GPUs held by the %s below measured as "
                    "idle; CPU work was not what was judged. Reply if that reading is "
                    "wrong." % word)
        return ("Nothing has been canceled. The %s below measured as idle. Reply if that "
                "reading is wrong." % word)
    if cancelled:
        return ("The %s below %s no longer running. You are welcome to resubmit; reply if "
                "we read %s wrongly." % (word, "is" if one else "are",
                                         "it" if one else "them"))
    return ("Nothing has been canceled. This is a dry run of a policy that is not "
            "switched on. No action is needed from you.")


def _cancelled(entry: dict) -> bool:
    return any(job.get("status") == DONE
               for group in entry["partitions"] for job in group["jobs"])


def compose(entry: dict, address: str, batch: str, source: str = "",
            template=_UNSET) -> EmailMessage:
    message = EmailMessage()
    message["To"] = address
    message["From"] = sender()
    message["X-Waste-Sweep-Batch"] = batch
    answer = reply_to()
    if answer:
        message["Reply-To"] = answer
    loaded = load_template() if template is _UNSET else template
    if loaded is None:
        subject, body = _builtin(entry, source)
    else:
        subject, text = loaded
        values = fields(entry, batch, source)
        body = string.Template(text).safe_substitute(values)
        subject = (string.Template(subject).safe_substitute(values) if subject
                   else _builtin(entry, source)[0])
    message["Subject"] = subject
    message.set_content(body)
    message.add_alternative(_as_html(entry, body, batch, source),
                            subtype="html")
    return message


_WRAPPED = ('margin:0;font-family:monospace;font-size:13px;'
            'white-space:pre-wrap;overflow-x:auto')


def html_fields(entry: dict, batch: str, source: str = "") -> dict[str, str]:
    """Everything is escaped except JOBS_TABLE, which is already markup."""
    values = {name: escape(value)
              for name, value in fields(entry, batch, source).items()}
    values["JOBS_TABLE"] = render_jobs_html(entry, source=source)
    return values


def _as_html(entry: dict, body: str, batch: str = "", source: str = "",
             template=_UNSET) -> str:
    """Without an HTML template, the plain body is wrapped in pre so padded columns survive."""
    loaded = load_html_template() if template is _UNSET else template
    if loaded is None:
        return ('<html><body><pre style="%s">%s</pre></body></html>'
                % (_WRAPPED, escape(body)))
    return string.Template(loaded).safe_substitute(html_fields(entry, batch, source))


def _builtin(entry: dict, source: str = "") -> tuple[str, str]:
    jobs = entry["jobs"]
    one = jobs == 1
    cancelled = _cancelled(entry)

    was = "was" if one else "were"
    measured = _measured_only(cancelled, source)
    cpu = _cpu_part(entry, source)
    outcome = ("%s been canceled" % ("has" if one else "have")) if cancelled \
        else "%s measured as idle" % was if measured \
        else "%s selected to be canceled" % was

    subject = ("[sgpu sweep] %d idle %s job%s of yours%s"
               % (jobs, "CPU" if cpu else "GPU", "" if one else "s",
                  "" if measured else
                  " %s %s" % (was, "canceled" if cancelled else
                              "selected to be canceled")))

    note = "" if cpu else _partly_note(entry)
    if cpu:
        lines = textwrap.wrap(
            "%s of your running jobs %s measured as idle on the CPUs %s hold%s, "
            "by two independent checks."
            % ("One" if one else str(jobs), was, "it" if one else "they",
               "s" if one else ""), 76) + [""]
    elif note:
        lines = [
            "Each job was measured as idle on one GPU or more, by two independent checks.",
            "",
        ]
    else:
        lines = [
            "%s of your running jobs %s measured as idle on the %s, by two independent"
            % ("One" if one else str(jobs), was,
               "GPU it holds" if one else "GPUs they hold"),
            "checks." if measured else "checks, and %s." % outcome,
            "",
        ]
    if cancelled:
        lines += [
            "The %s below %s no longer running. You are welcome to resubmit; if the work"
            % ("job" if one else "jobs", "is" if one else "are"),
            "was real and we read it wrongly, please reply and tell us. The measurement",
            "and the reason it was judged idle are given for each job so that you can",
            "check them.",
            "",
        ]
    else:
        lines += textwrap.wrap(_outcome(one, cancelled, source, _any_idle(entry)) + note,
                               76) + [""]
    lines += [render_jobs(entry, source=source), ""]
    if not cancelled:
        lines += [
            "If this is wrong (the job was between phases, or the CPU work is not",
            "visible to the exporters), please reply and say so.",
        ] if cpu else [
            "If this is wrong (the job was between phases, or the GPU work is not",
            "visible to the exporters), please reply and say so.",
        ]
    return subject, "\n".join(lines)


def redirect_to() -> str:
    return settings.pick(None, TEST_EMAIL_ENV, mail_settings().test_email, "")


def mail_gate() -> settings.Gate:
    configured = mail_settings()
    return settings.Gate(stage="mail", only=configured.only,
                         never=configured.never.plus(
                             settings.as_list(os.environ.get(NEVER_ENV, ""))))


def _recorded_as(job: dict, source: str) -> str:
    """What a job's notice is recorded as being about.

    A notice about a canceled job is about the cancellation whatever the round notifies
    about, so it is recorded as KILLED and keeps a delivery record of its own beside an
    earlier warning or dry-run notice of the job.
    """
    return KILLED if job.get("status") == DONE else source


def _sources(source: str | Sequence[str]) -> tuple[str, ...]:
    return (source,) if isinstance(source, str) else tuple(source) or ("",)


def notice_class(job: dict, sources: Sequence[str]) -> str:
    """The class a job is told about, or "" when that class is of the other job kind."""
    classes = [word for word in job.get("classes", ()) if word in LABEL_KIND]
    if len(sources) > 1:
        for word in WARNINGS:
            if word in sources and word in classes:
                return word
    told = sources[0]
    if told in LABEL_KIND and classes and LABEL_KIND[told] not in {LABEL_KIND[word] for word in classes}:
        return ""
    return told


def _by_outcome(users: Sequence[dict], source: str | Sequence[str]) -> list[tuple[dict, str]]:
    """Each user's notice split by canceled jobs, told as KILLED, and by the notice class of the rest."""
    sources = _sources(source)
    out = []
    for entry in users:
        part = _only(entry, lambda job: job.get("status") == DONE)
        if part["jobs"]:
            out.append((part, KILLED))
        for told in sources:
            part = _only(entry, lambda job, told=told: job.get("status") != DONE
                         and notice_class(job, sources) == told)
            if part["jobs"]:
                out.append((part, told))
    return out


def _only(entry: dict, keep) -> dict:
    kept = [dict(group, jobs=[job for job in group["jobs"] if keep(job)])
            for group in entry.get("partitions", [])]
    kept = [group for group in kept if group["jobs"]]
    return dict(entry, partitions=kept, jobs=sum(len(group["jobs"]) for group in kept))


def _within(entry: dict, gate: settings.Gate) -> tuple[dict, list[tuple[dict, str, str]]]:
    kept, blocked = [], []
    for group in entry.get("partitions", []):
        allowed = []
        for job in group["jobs"]:
            reason = gate.blocks(partition=group["partition"],
                                 account=str(job.get("account", "")),
                                 user=entry.get("user", ""))
            (blocked.append((job, group["partition"], reason)) if reason
             else allowed.append(job))
        if allowed:
            kept.append(dict(group, jobs=allowed))
    remaining = dict(entry, partitions=kept,
                     jobs=sum(len(group["jobs"]) for group in kept))
    return remaining, blocked


def held_refused(db, pairs: Sequence[tuple[str, str]]) -> dict[tuple[str, str], str]:
    """Held text for each (run_id, partition) that a gate refuses."""
    refused = {pair: query.gate_refusal(db, *pair) for pair in pairs}
    return {pair: HELD + why for pair, why in refused.items() if why is not None}


def held_unread(pairs: Sequence[tuple[str, str]]) -> dict[tuple[str, str], str]:
    return {pair: HELD + NO_JUDGMENT for pair in pairs}


def held_in(store: str, grouped: dict) -> dict[tuple[str, str], str]:
    """Held text per run and partition of the uncanceled jobs; every pair if the store is unread."""
    pairs = sorted({(job.get("run_id", ""), group["partition"])
                    for entry in grouped.get("users", []) for group in entry["partitions"]
                    for job in group["jobs"] if job.get("status") != DONE})
    if not pairs:
        return {}
    if not records.present(store):
        return held_unread(pairs)
    try:
        db = query.connect(store)
        try:
            return held_refused(db, pairs)
        finally:
            db.close()
    except (OSError, ValueError, sqlite3.Error, settings.ConfigError):
        return held_unread(pairs)


def _unheld(entry: dict, held: dict[tuple[str, str], str]
            ) -> tuple[dict, list[tuple[dict, str, str]]]:
    """Splits off the jobs of ``entry`` whose run and partition are held, unless canceled."""
    kept, stopped = [], []
    for group in entry.get("partitions", []):
        allowed = []
        for job in group["jobs"]:
            reason = (None if job.get("status") == DONE
                      else held.get((job.get("run_id", ""), group["partition"])))
            (stopped.append((job, group["partition"], reason)) if reason
             else allowed.append(job))
        if allowed:
            kept.append(dict(group, jobs=allowed))
    remaining = dict(entry, partitions=kept,
                     jobs=sum(len(group["jobs"]) for group in kept))
    return remaining, stopped


def unknown_recipients_path() -> str:
    configured = settings.beside_config(mail_settings().unknown_recipients)
    return settings.pick(None, UNKNOWN_ENV, configured, "")


def note_unknown(users: Sequence[str], path: str = "") -> str | None:
    if not path or not users:
        return None
    try:
        known = {str(k): str(v) for k, v in load_toml(path).items() if not isinstance(v, dict)}
        for user in users:
            known.setdefault(user, "")
        write_atomic(path, records.toml_table(known), FILE_MODE)
    except (OSError, ValueError) as exc:
        print("email-user: could not record the unknown recipients in %s (%s). They are in "
              "the store either way; see `sgpu sweep recipients check`."
              % (_cliutil.redact_path(path), _cliutil.redact_path(str(exc))), file=sys.stderr)
        return None
    return path


def copy_to() -> str:
    return settings.pick(None, COPY_ENV, mail_settings().copy_email, "")


def _recorded(outcome: tuple[str, str], mode: str, elsewhere: str) -> tuple[str, str]:
    status, detail = outcome
    if status != DONE:
        return status, detail
    if mode == settings.TEST:
        return PLANNED, "test: sent to %s, so the user is still owed this" % elsewhere
    if elsewhere:
        return DONE, "redirected to %s" % elsewhere
    return status, detail


def skipped_reasons(records: Sequence[Decision]) -> tuple[list[str], list[str], list[str]]:
    skipped = [record for record in records if record.status == SKIPPED]
    missing, excluded, stopped = [], [], []
    for record in skipped:
        detail = record.detail or ""
        side = (missing if detail.startswith(NO_ADDRESS)
                else stopped if detail.startswith(HELD) else excluded)
        side.append(record.user)
    return sorted(set(missing)), sorted(set(excluded)), sorted(set(stopped))


WITH_THE_TRANSPORT = ("the round stopped while the mail transport had this notice, before its "
                      "answer was recorded, so it may have been delivered")
RAISED_IN_TRANSPORT = ("the mail transport failed with %s while it had this notice, before it "
                       "answered, so it may have been delivered")


def notify(grouped: dict, recipients: dict[str, str], notices_dir: str,
           domain: str | None = None, mode: str = settings.DRY,
           file_them: bool = True, gate: settings.Gate | None = None,
           source: str | Sequence[str] = "",
           journal: Callable[[Decision], None] | None = None,
           held: dict[tuple[str, str], str] | None = None) -> list[Decision]:
    """One notice per user and outcome; ``journal`` gets each job's record, ``sending`` before a send."""
    batch = grouped.get("batch", "")
    decided_at = utcnow()
    elsewhere = redirect_to()
    archive = "" if mode == settings.TEST else copy_to()
    gate = mail_gate() if gate is None else gate
    template = load_template()
    out: list[Decision] = []
    note = journal or (lambda _one: None)

    def add(one: Decision) -> None:
        out.append(one)
        note(one)

    unknown: list[str] = []
    for whole, told in _by_outcome(grouped.get("users", []), source):
        user = whole["user"]
        whole, stopped = _unheld(whole, held or {})
        for job, partition, reason in stopped:
            add(decision.for_job(job, decision.EMAIL, SKIPPED, reason, decided_at,
                                 target="", batch=batch, source=_recorded_as(job, told),
                                 partition=partition, user=user))
        entry, blocked = _within(whole, gate)
        for job, partition, reason in blocked:
            add(decision.for_job(job, decision.EMAIL, SKIPPED, reason, decided_at,
                                 target="", batch=batch, source=_recorded_as(job, told),
                                 partition=partition, user=user))
        if not entry["partitions"]:
            continue
        address = address_for(user, recipients, domain)
        attempt = decision.new_attempt() if address and mode == settings.EXECUTE else ""
        jobs = [decision.for_job(job, decision.EMAIL, FAILED, WITH_THE_TRANSPORT, decided_at,
                                 target=address, batch=batch, source=_recorded_as(job, told),
                                 partition=group["partition"], user=user, outcome=SENDING,
                                 attempt=attempt)
                for group in entry["partitions"] for job in group["jobs"]]
        outcome = ""
        if address:
            message = compose(entry, address, batch, told, template)
            if elsewhere:
                message["X-Waste-Sweep-Would-Go-To"] = address
                message.replace_header("To", elsewhere)
            if archive:
                message["Bcc"] = archive
            if file_them:
                _write_notice(message, notices_dir, batch,
                              user if told == _sources(source)[0] else "%s+%s" % (user, told))
            if mode == settings.EXECUTE:
                for one in jobs:
                    note(dataclasses.replace(one, detail=_with_caveat(one.detail, one)))
            try:
                status, detail = _recorded(send(message, settings.arms(mode)), mode, elsewhere)
            except Exception as exc:
                if mode == settings.EXECUTE:
                    for one in jobs:
                        add(dataclasses.replace(one, outcome=UNKNOWN, detail=_with_caveat(
                            RAISED_IN_TRANSPORT % type(exc).__name__, one)))
                raise
            if status == UNKNOWN:
                status = FAILED
                outcome = UNKNOWN if mode == settings.EXECUTE else ""
        else:
            status, detail = SKIPPED, "%s%s" % (NO_ADDRESS, user)
            unknown.append(user)
        for one in jobs:
            add(dataclasses.replace(one, status=status, detail=_with_caveat(detail, one),
                                    outcome=outcome))
    if file_them:
        note_unknown(unknown, unknown_recipients_path())
    return out


def _with_caveat(detail: str, one: Decision) -> str:
    return "; ".join(part for part in (detail, one.caveat) if part)


def _write_notice(message: EmailMessage, notices_dir: str, batch: str, user: str) -> str:
    target = os.path.join(notices_dir, "%s-%s.eml" % (stamp(batch), user))
    return write_atomic(target, message.as_string(), FILE_MODE)


def records_path(out_dir: str, batch: str) -> str:
    """A new records file for this batch; an earlier one for the same batch is never replaced."""
    base = os.path.join(out_dir, "email_%s" % stamp(batch))
    path, number = base + ".jsonl", 1
    while glob.glob(glob.escape(path) + "*"):
        path, number = "%s-%d.jsonl" % (base, number), number + 1
    return path


def send_recorded(grouped: dict, recipients: dict[str, str], notices_dir: str, out_dir: str,
                  **options) -> tuple[list[Decision], str | None]:
    """notify(), with every record written to disk before the next user is mailed."""
    journal = Journal(records_path(out_dir, grouped.get("batch", "")))
    try:
        records_out = notify(grouped, recipients, notices_dir,
                             journal=lambda one: journal.write(one.to_dict()), **options)
    finally:
        journal.close()
    return records_out, (journal.path if journal.lines else None)


@dataclasses.dataclass(frozen=True)
class EmailUsersArgs:
    grouping: str | None = None
    out: str | None = None
    notices: str | None = None
    check_transport: bool = False
    recipients: str | None = None
    test: bool = False
    execute: bool = False
    db: str = ""

    @property
    def mode(self) -> str:
        return TEST if self.test else EXECUTE if self.execute else settings.DRY


def run_from(args: "EmailUsersArgs") -> int:
    if args.check_transport:
        return report_transport()
    missing = [name for name, value in (("FILE", args.grouping), ("--out", args.out),
                                       ("--notices", args.notices)) if not value]
    if missing:
        print("email-user: missing %s. Composing a notice needs a grouping to read and two\n"
              "            directories to write to. For the transport alone, pass "
              "--check-transport." % ", ".join(missing), file=sys.stderr)
        return 2
    for flag, directory in (("--out", args.out), ("--notices", args.notices)):
        problem = _cliutil.unwritable_directory(directory)
        if problem:
            print("email-user: cannot write into %s %s: %s. Nothing was composed or sent."
                  % (flag, directory, problem), file=sys.stderr)
            return 2
    where = check_audience(args.mode)

    if settings.arms(args.mode):
        print("email-user: --%s; mail will be sent %s, via %s"
              % (args.mode,
                 "to %s and nobody else" % where if where else "to the users themselves",
                 transport()), file=sys.stderr)
        problem = transport_problem()
        if problem:
            print("email-user: this transport cannot send: %s" % problem, file=sys.stderr)

    if not os.path.exists(args.grouping):
        print("email-user: no %s; nobody to notify" % args.grouping, file=sys.stderr)
        return 0
    with open(args.grouping) as handle:
        grouped = json.load(handle)

    armed = settings.arms(args.mode)
    with settings.round_lock(settings.layout().base, active=armed,
                             store=args.db or settings.layout().db):
        try:
            earlier = sent_before(args.out, grouped.get("batch", "")) if armed else ""
        except UnreadableHistory as exc:
            print("email-user: batch %s: %s, so whether it was already sent cannot be told, and "
                  "nothing was sent. Repair it or move it aside, then send again."
                  % (grouped.get("batch", ""), exc), file=sys.stderr)
            return 1
        if earlier:
            print("email-user: batch %s was already sent (%s). Sending it again would mail the "
                  "same people twice; group the decisions again for a new batch."
                  % (grouped.get("batch", ""), earlier), file=sys.stderr)
            return 1
        return _send_grouped(args, grouped)


class UnreadableHistory(Exception):
    """A records file of a batch that cannot be read in full, or a directory of them that
    cannot be listed."""

    def __init__(self, path: str, problem: str, what: str = "cannot be read in full") -> None:
        super().__init__(_cliutil.redact_path("%s %s (%s)" % (path, what, problem)))


def _journal(path: str) -> tuple[list[dict], str]:
    """The records a journal holds up to its first unreadable line, and why it stops there."""
    rows: list[dict] = []
    try:
        with open(path, encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError as exc:
                    return rows, "line %d is not a whole record: %s" % (number, exc)
                if not isinstance(row, dict):
                    return rows, "line %d is not a record" % number
                rows.append(row)
    except (OSError, ValueError) as exc:
        return rows, str(exc)
    return rows, ""


def sent_before(out_dir: str, batch: str) -> str:
    """The records file of an earlier armed send of this batch, if there is one.

    An armed send asks under the round lock and holds it until its records are written, so
    no other sender can record the batch between the answer and the send. A records file of
    the batch that cannot be read in full raises UnreadableHistory, unless the part that can be
    read already shows a send: a torn last line may be the record of one. So does ``out_dir``
    when it cannot be listed, since a directory that cannot be read may hold such a file; only
    one that does not exist holds none.
    """
    if not batch:
        return ""
    try:
        found = records.listed(out_dir, glob.escape("email_%s" % stamp(batch)) + "*.jsonl*")
    except OSError as exc:
        raise UnreadableHistory(out_dir, exc.strerror or str(exc), "cannot be listed") from exc
    for candidate in found:
        rows, problem = _journal(candidate)
        if any(row.get("status") in (DONE, FAILED) for row in rows):
            return candidate
        if problem:
            raise UnreadableHistory(candidate, problem)
    return ""


def composed_messages(records: Sequence[Decision]) -> int:
    """The notices composed: one for each user and source with a record that is not skipped."""
    return len({(one.user, one.source) for one in records if one.status != SKIPPED})


def _send_grouped(args: "EmailUsersArgs", grouped: dict) -> int:
    recipients = load_recipients(args.recipients)
    held = held_in(args.db or settings.layout().db, grouped)
    records, target = send_recorded(grouped, recipients, args.notices, args.out, mode=args.mode,
                                    held=held)
    composed = composed_messages(records)
    missing, excluded, stopped = skipped_reasons(records)
    print("email-user: %d message(s) for %d job(s) -> %s"
          % (composed, len(records), os.path.basename(target or "")), file=sys.stderr)
    if target:
        print(target)
    if missing:
        print("email-user: no address for %s; recorded as skipped, add them to %s"
              % (", ".join(missing), args.recipients or RECIPIENTS_ENV), file=sys.stderr)
    if excluded:
        print("email-user: %s outside [mail.only]/[mail.never]; not written to"
              % ", ".join(excluded), file=sys.stderr)
    if stopped:
        print("email-user: notices for %s held by the health gate; recorded as skipped"
              % ", ".join(stopped), file=sys.stderr)
    failed = sorted({r.user for r in records if r.status == FAILED})
    if failed:
        print("email-user: failed for %s; see query.py actions --status failed"
              % ", ".join(failed), file=sys.stderr)
        return 1
    return 0


def main(argv=None) -> int:
    from sgpu.sweep import cli
    return cli.invoke(argv, command="email-users")
