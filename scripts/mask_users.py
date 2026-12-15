#!/usr/bin/env python3
"""Replace user, account, QOS and partition names on stdin with stable pseudonyms.

Usage: mask_users.py [--names-in CAPTURE] [NAME ...] < capture.txt

Masks each NAME and, with --names-in, every name that CAPTURE shows: the User, Account and
Partition lines of a sgpu scope header, the USER, ACCOUNT, QOS and PARTITION columns of its job
tables, the user lines of a sgpu view outline and the user, account and partition its fetching
line names. Only names that appear in the text are replaced. Users become alice, bob, carol and
so on, in sorted order. An account becomes lab_ followed by the pseudonym of the user name it
contains, or by a fresh pseudonym; a NAME with three or more underscore-separated parts is taken
as an account. QOS names become qos, qos2 and so on, and partition names gpu, gpu2 and so on;
these two are replaced only as whole words, so a partition called gpu leaves sgpu as it is. Each
replacement is padded or cut to the length of the name it replaces, so table columns stay
aligned.

CAPTURE is refused when it shows names that cannot be told apart from the rest of its text: a
job table with a NAME column, a job row that does not line up with its table header, a --group
table, or the job line of --per-gpu or --per-node, which names the job. With a refused capture,
or with no user or account name given or found, nothing is written and the exit status is 1.
"""

import argparse
import re
import sys

PSEUDONYMS = ("alice", "bob", "carol", "dave", "erin",
              "frank", "grace", "heidi", "ivan", "judy")

ANSI = re.compile(r"\x1b\[[0-9;]*m")
ESCAPES = re.compile(r"(\x1b\[[0-9;]*m)")
HEADER = re.compile(r"^\s*(User|Account|Partition):\s+(.*?)\s*$")
OUTLINE_USER = re.compile(r"^(\S+)  \(\d+ jobs, \d+ samples\)$")
FETCHING = re.compile(r"^sgpu view: fetching (.*)$")
SELECTED = re.compile(r"\b(user|account|partition) (\S+)")
JOBID = re.compile(r"^\d+(?:[_+][\w\[\],-]+)?$")
UNIT_JOB = re.compile(r"^Job \S+  \[")
PLACEHOLDERS = frozenset({"", "-", "?"})
KINDS = ("user", "account", "qos", "partition")
COLUMNS = {"USER": "user", "ACCOUNT": "account", "QOS": "qos", "PARTITION": "partition"}
STEMS = {"qos": "qos", "partition": "gpu"}


class Unreadable(Exception):
    """A capture shows names that cannot be told apart from the rest of its text."""


def pseudonym(index: int) -> str:
    return PSEUDONYMS[index] if index < len(PSEUDONYMS) else "u%d" % index


def numbered(stem: str, index: int) -> str:
    return stem if index == 0 else "%s%d" % (stem, index + 1)


def fit(replacement: str, width: int) -> str:
    return replacement[:width].ljust(width)


def kind_of(name: str) -> str:
    return "account" if len(name.split("_")) >= 3 else "user"


def note(names: dict, value: str, kind: str) -> None:
    """A name seen as two kinds keeps the one listed first in KINDS."""
    for name in (part.strip() for part in value.split(",")):
        if name in PLACEHOLDERS or name.startswith("("):
            continue
        if name not in names or KINDS.index(kind) < KINDS.index(names[name]):
            names[name] = kind


def of_kind(names: dict, kind: str) -> list:
    return sorted(name for name, each in names.items() if each == kind)


def mapping(names: dict, text: str = "") -> dict:
    present = {name: kind for name, kind in names.items() if not text or name in text}
    users = of_kind(present, "user")
    fake = {name: pseudonym(i) for i, name in enumerate(users)}
    for account in of_kind(present, "account"):
        owner = next((u for u in users if u in account), None)
        fake[account] = "lab_%s" % (fake[owner] if owner else pseudonym(len(fake)))
    for kind, stem in STEMS.items():
        fake.update((name, numbered(stem, i)) for i, name in enumerate(of_kind(present, kind)))
    return fake


def replace_words(text: str, name: str, replacement: str) -> str:
    """A color escape next to the name counts as a word break."""
    word = re.compile(r"(?<![\w-])%s(?![\w-])" % re.escape(name))
    return "".join(part if index % 2 else word.sub(replacement, part)
                   for index, part in enumerate(ESCAPES.split(text)))


def mask(text: str, names: dict) -> str:
    """Longest name first, so a user name inside an account name does not split the account."""
    fake = mapping(names, text)
    for name in sorted(fake, key=len, reverse=True):
        replacement = fit(fake[name], len(name))
        if names[name] in STEMS:
            text = replace_words(text, name, replacement)
        else:
            text = text.replace(name, replacement)
    return text


def printed_names(text: str) -> dict:
    """Each name the capture shows, with its kind.

    A job table runs from a header naming JOBID and an identity column to the first line that
    is not a job row. Its cells are read by position, so every row must line up with the header.
    """
    names: dict = {}
    table = None
    for line in ANSI.sub("", text).splitlines():
        fields = line.split()
        if "JOBID" in fields and "NAME" in fields:
            raise Unreadable("a job table with a NAME column shows job names")
        if fields[:1] == ["GROUP"] and "USER" in fields:
            raise Unreadable("the GROUP column of a --group table mixes partition and user names")
        if "JOBID" in fields and not COLUMNS.keys().isdisjoint(fields):
            table = (fields.index("JOBID"), len(fields),
                     [(i, COLUMNS[field]) for i, field in enumerate(fields) if field in COLUMNS])
            continue
        if table and set(line.strip()) == {"-"}:
            continue
        if table and len(fields) > table[0] and JOBID.match(fields[table[0]]):
            if len(fields) != table[1]:
                raise Unreadable("the row of job %s does not line up with its table header"
                                 % fields[table[0]])
            for index, kind in table[2]:
                note(names, fields[index], kind)
            continue
        table = None
        if UNIT_JOB.match(line):
            raise Unreadable("a job line of --per-gpu or --per-node shows the job name")
        header = HEADER.match(line)
        if header:
            note(names, header.group(2), header.group(1).lower())
        outline = OUTLINE_USER.match(line)
        if outline:
            note(names, outline.group(1), "user")
        fetching = FETCHING.match(line)
        if fetching:
            for kind, value in SELECTED.findall(fetching.group(1)):
                note(names, value, kind)
    return names


def main(argv) -> int:
    parser = argparse.ArgumentParser(
        prog="mask_users.py",
        description="Replace user, account, QOS and partition names on stdin with stable "
                    "pseudonyms.")
    parser.add_argument("--names-in", metavar="CAPTURE",
                        help="also mask every user, account, QOS and partition name this "
                             "capture shows")
    parser.add_argument("names", nargs="*", metavar="NAME",
                        help="a user or account name to mask")
    args = parser.parse_args(argv)
    names = {name: kind_of(name) for name in args.names if name}
    if args.names_in:
        try:
            with open(args.names_in, encoding="utf-8") as capture:
                found = printed_names(capture.read())
        except Unreadable as problem:
            print("mask_users.py: %s in %s; nothing written" % (problem, args.names_in),
                  file=sys.stderr)
            return 1
        for name, kind in found.items():
            note(names, name, kind)
    if not {"user", "account"} & set(names.values()):
        where = " in %s" % args.names_in if args.names_in else ""
        print("mask_users.py: no user or account name to mask%s; nothing written" % where,
              file=sys.stderr)
        return 1
    sys.stdout.write(mask(sys.stdin.read(), names))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
