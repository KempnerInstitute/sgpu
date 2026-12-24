#!/bin/bash
set -uo pipefail

usage() {
    cat <<'USAGE'
Usage: enforce.sh [dry-run|execute] [sgpu sweep run options]

The kill stage of a sweep round: sgpu sweep run --kill, against
configfiles/sweep-enforce.toml or the file named by SGPU_SWEEP_ENFORCE_CONFIG.

  ./bin/sweep/enforce.sh                      decide and record; cancels nothing
  ./bin/sweep/enforce.sh execute              would run scancel; refused in sgpu 0.1.1
  ./bin/sweep/enforce.sh dry-run --run 3      any further argument reaches sgpu sweep run

sgpu 0.1.1 does not cancel jobs. Canceling is built and tested against a faked
Slurm, and a later release turns it on after a live test; until then execute is
refused with exit status 2 before any Slurm command runs.

Which jobs may be canceled is [kill.only] in that file. It must name at least one
partition, account or user: an empty allowlist permits nothing. How many jobs is
[kill] max_kills, and which observations is [kill] run. Whether to cancel is the
mode word above and lives nowhere else: it is an argument so that no script and
no config file carries it.

There is no test mode, because a cancellation cannot be partly real. The stage
refuses instead: going over max_kills fails the whole round rather than canceling
a subset.

Notices are not sent from here. Run email.sh afterwards; keeping the two stages
apart is what lets each one have its own allowlist.

Every flag the round itself takes:  sgpu sweep run --help
USAGE
}

MODE=dry-run
case "${1-}" in
    dry-run|execute) MODE=$1; shift ;;
    -h|--help) usage; exit 0 ;;
    ""|-*) ;;
    *) echo "enforce.sh: $1 is not a mode. Use dry-run (the default) or execute." >&2
       exit 2 ;;
esac

. "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh" || exit 1

CONFIG="${SGPU_SWEEP_ENFORCE_CONFIG:-$SGPU_ROOT/configfiles/sweep-enforce.toml}"

echo "### sgpu sweep run --kill $MODE   [$CONFIG]"
exec "${SWEEP[@]}" run --config "$CONFIG" --kill "$MODE" "$@"
