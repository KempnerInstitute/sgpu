import dataclasses
import json
import os
import sys

from sgpu import _cliutil

from .decision import Decision
from .records import present, read_jsonl, stamp, utcnow, write_atomic

SCHEMA_VERSION = 1


def read_decisions(paths: list[str]) -> list[dict]:
    out: list[Decision] = []
    for path in paths:
        out.extend(Decision.from_records(read_jsonl(path)))
    return out


def group(decisions: list[Decision], batch: str = "") -> dict:
    batch = batch or utcnow()
    users: dict[str, dict[str, list[dict]]] = {}
    for decision in decisions:
        if not decision.notifiable:
            continue
        user = decision.user or "?"
        partition = decision.partition or "?"
        users.setdefault(user, {}).setdefault(partition, []).append({
            "jobid": decision.jobid,
            "jobid_raw": decision.jobid_raw,
            "name": decision.name,
            "summary": decision.summary,
            "metrics": decision.metrics,
            "classes": decision.classes,
            "account": decision.account,
            "gpus": decision.gpus,
            "run_id": decision.run_id,
            "start_s": decision.start_s,
            "status": decision.status,
            "caveat": decision.caveat,
        })
    return {
        "schema": SCHEMA_VERSION,
        "batch": batch,
        "users": [
            {
                "user": user,
                "jobs": sum(len(js) for js in partitions.values()),
                "partitions": [
                    {"partition": partition,
                     "jobs": sorted(partitions[partition], key=lambda j: j["jobid"])}
                    for partition in sorted(partitions)
                ],
            }
            for user, partitions in sorted(users.items())
        ],
    }


def write_group(grouped: dict, out_dir: str) -> str:
    target = os.path.join(out_dir, "usergroup_%s.json" % stamp(grouped["batch"]))
    return write_atomic(target, json.dumps(grouped, indent=2, sort_keys=True) + "\n")


@dataclasses.dataclass(frozen=True)
class GroupUsersArgs:
    decisions: tuple[str, ...] = ()
    out: str = ""
    batch: str = ""


def run_from(args: "GroupUsersArgs") -> int:
    """Group the decision files that exist; one that cannot be looked up stops the grouping
    with status 1, since skipping it would drop the notices it owes."""
    problem = _cliutil.unwritable_directory(args.out)
    if problem:
        print("user-group: cannot write into --out %s: %s. Nothing was grouped."
              % (args.out, problem), file=sys.stderr)
        return 2
    found = []
    for path in args.decisions:
        try:
            if present(path):
                found.append(path)
        except OSError as exc:
            print("user-group: %s could not be looked up (%s), so nothing was grouped: "
                  "skipping it would drop the notices it owes. Group again once it can be "
                  "read." % (path, exc.strerror or exc), file=sys.stderr)
            return 1
    if not found:
        print("user-group: no decision files; nothing was planned this round",
              file=sys.stderr)
        return 0
    grouped = group(read_decisions(found), args.batch)
    if not grouped["users"]:
        print("user-group: nothing notifiable in %d file(s)" % len(found),
              file=sys.stderr)
        return 0
    try:
        target = write_group(grouped, args.out)
    except OSError as exc:
        print("user-group: cannot write the grouping into %s: %s"
              % (args.out, exc.strerror or exc), file=sys.stderr)
        return 1
    print("user-group: %d user(s), %d job(s) -> %s"
          % (len(grouped["users"]), sum(u["jobs"] for u in grouped["users"]),
             os.path.basename(target)), file=sys.stderr)
    print(target)
    return 0


def main(argv=None) -> int:
    from sgpu.sweep import cli
    return cli.invoke(argv, command="group-users")
