import csv
import dataclasses
import os
import sys
from collections.abc import Sequence

from sgpu import _cliutil

from . import email_user, records, settings
from .records import load_toml, utcnow, write_atomic

FILE_MODE = records.FILE_MODE

USER_COLUMN, ADDRESS_COLUMN = 0, 1


def plausible(address: str) -> bool:
    if address.count("@") != 1 or any(c.isspace() for c in address):
        return False
    local, _, domain = address.partition("@")
    return bool(local) and "." in domain and not domain.startswith(".")


def _looks_like_a_header(row: Sequence[str]) -> bool:
    return any(cell.strip().lower() in ("username", "user", "email", "address")
               for cell in row[:2])


def read_roster(path: str) -> tuple[dict[str, str], list[str]]:
    table: dict[str, str] = {}
    complaints: list[str] = []
    with open(path, newline="") as handle:
        for number, row in enumerate(csv.reader(handle), start=1):
            if not row or not any(cell.strip() for cell in row):
                continue
            if number == 1 and _looks_like_a_header(row):
                continue
            if len(row) <= ADDRESS_COLUMN:
                complaints.append("line %d: fewer than %d columns: %r"
                                  % (number, ADDRESS_COLUMN + 1, row))
                continue
            user = row[USER_COLUMN].strip()
            address = row[ADDRESS_COLUMN].strip()
            if not user:
                complaints.append("line %d: no username" % number)
            elif not plausible(address):
                complaints.append("line %d: %s has no usable address (%r)"
                                  % (number, user, address))
            elif user in table and table[user] != address:
                complaints.append("line %d: %s appears twice, as %s and %s; keeping the first"
                                  % (number, user, table[user], address))
            else:
                table.setdefault(user, address)
    return table, complaints


def merge(existing: dict[str, str], roster: dict[str, str],
          force: bool = False) -> tuple[dict[str, str], list[str], list[str]]:
    merged = dict(existing)
    added, conflicts = [], []
    for user, address in sorted(roster.items()):
        if user not in merged:
            merged[user] = address
            added.append(user)
        elif merged[user] != address:
            conflicts.append("%s: keeping %s, roster says %s"
                             % (user, merged[user], address)
                             if not force else
                             "%s: taking %s from the roster, was %s"
                             % (user, address, merged[user]))
            if force:
                merged[user] = address
    return merged, added, conflicts


def as_toml(table: dict[str, str]) -> str:
    """The recipients file: one key per user and nothing else, so no comment travels with it."""
    return records.toml_table(table)


def write(path: str, table: dict[str, str]) -> str:
    write_atomic(path, as_toml(table), FILE_MODE)
    reread = {str(k): str(v) for k, v in load_toml(path).items()
              if not isinstance(v, dict)}
    if reread != table:
        missing = sorted(set(table) - set(reread))
        changed = sorted(k for k in set(table) & set(reread) if table[k] != reread[k])
        raise settings.ConfigError(
            "%s did not read back as it was written; %d name(s) lost, %d changed%s"
            % (path, len(missing), len(changed),
               ": %s" % ", ".join((missing + changed)[:5]) if missing or changed else ""))
    return path


@dataclasses.dataclass(frozen=True)
class BuildArgs:
    roster: str = ""
    out: str | None = None
    force: bool = False
    no_write: bool = False


@dataclasses.dataclass(frozen=True)
class CheckArgs:
    since: str = "30d"
    db: str = ""


def build(args: "BuildArgs") -> int:
    target = args.out or email_user.recipients_path()
    if not target:
        print("recipients: nowhere to write. Pass --out PATH, or set [mail] recipients_file\n"
              "            in %s and re-run."
              % (settings.find_config() or "config.toml"), file=sys.stderr)
        return 2
    problem = "" if args.no_write else _cliutil.unwritable_file(target, replaced=True)
    if problem:
        print("recipients: cannot write %s: %s. Nothing was written." % (target, problem),
              file=sys.stderr)
        return 2
    if not os.path.exists(args.roster):
        print("recipients: no roster at %s" % args.roster, file=sys.stderr)
        return 2

    roster, complaints = read_roster(args.roster)
    existing = {str(k): str(v) for k, v in load_toml(target).items()
                if not isinstance(v, dict)}
    merged, added, conflicts = merge(existing, roster, args.force)

    print("recipients: %s; %d row(s) usable" % (args.roster, len(roster)), file=sys.stderr)
    for complaint in complaints:
        print("  unusable: %s" % complaint, file=sys.stderr)
    if existing:
        print("  %s already names %d" % (target, len(existing)), file=sys.stderr)
    for conflict in conflicts:
        print("  differs: %s" % conflict, file=sys.stderr)
    if conflicts and not args.force:
        print("  ^ %d kept as they are. Re-run with --force to take the roster's version."
              % len(conflicts), file=sys.stderr)

    if args.no_write:
        print("recipients: --no-write; would write %d address(es) to %s (%d new)"
              % (len(merged), target, len(added)), file=sys.stderr)
        return 0
    if not merged:
        print("recipients: nothing usable in %s; %s not written"
              % (args.roster, target), file=sys.stderr)
        return 1

    try:
        write(target, merged)
    except OSError as exc:
        print("recipients: cannot write %s: %s" % (target, exc.strerror or exc),
              file=sys.stderr)
        return 1
    print("recipients: %d address(es) -> %s (mode %04o), %d new, from %s at %s"
          % (len(merged), target, FILE_MODE, len(added), args.roster, utcnow()),
          file=sys.stderr)
    print("recipients: edit it freely; the next build keeps an entry already there unless "
          "--force is given", file=sys.stderr)
    print(target)
    return 1 if complaints else 0


SKIPPED = """
SELECT user                     AS username,
       COUNT(DISTINCT jobid)    AS jobs,
       MAX(decided_at)          AS last_time
  FROM job_actions
 WHERE action = 'email' AND status = 'skipped'
   AND detail LIKE '{prefix}%'
   AND decided_at >= ?
 GROUP BY user
 ORDER BY jobs DESC, user
""".format(prefix=email_user.NO_ADDRESS)

CONFIRMED = """
SELECT user                     AS username,
       COUNT(DISTINCT jobid)    AS jobs,
       MAX(observed_at)         AS last_time
  FROM job_observations
 WHERE qualified = 1 AND observed_at >= ?
 GROUP BY user
 ORDER BY jobs DESC, user
"""


def check(args: "CheckArgs") -> int:
    from . import query

    since = query.since_instant(args.since)
    path = email_user.recipients_path()
    known = email_user.load_recipients()
    domain = settings.pick(None, email_user.DOMAIN_ENV,
                           email_user.mail_settings().domain, "")
    print("recipients: %s names %d"
          % (path or "<none: [mail] recipients_file unset>", len(known)), file=sys.stderr)
    if domain:
        print("            [mail] domain is %s, so anybody unnamed is guessed at rather "
              "than skipped" % domain, file=sys.stderr)

    db = query.connect(settings.layout(db=args.db).db)
    try:
        skipped, headers = query.query(db, SKIPPED, [since])
        confirmed, _ = query.query(db, CONFIRMED, [since])
    finally:
        db.close()

    unnamed = [row for row in confirmed if row[0] not in known]
    if skipped:
        print()
        print("passed over for want of an address, since %s:" % since)
        query.show(skipped, headers, as_csv=False,
                   note="  each of these jobs was canceled or selected and its owner was "
                        "not told.\n  Add them above and they come round again; a `skipped` "
                        "notice is offered\n  a second time, where a sent one never is.")
    if unnamed:
        print()
        print("confirmed wasteful and not in the list, since %s:" % since)
        query.show(unnamed, headers, as_csv=False,
                   note="  nobody has been passed over for these yet. They are who `--email "
                        "execute`\n  would skip next.")
    if not skipped and not unnamed:
        print()
        print("every user the store has seen since %s is named in the address list." % since)
    return 0


def main(argv=None) -> int:
    from sgpu.sweep import cli
    return cli.invoke(argv, command="recipients")
