#!/bin/bash
set -uo pipefail

usage() {
    cat <<'USAGE'
Usage: email.sh [dry-run|test|execute] [sgpu sweep run options]

The notify stage of a sweep round: sgpu sweep run --email, against
configfiles/sweep-email.toml or the file named by SGPU_SWEEP_EMAIL_CONFIG.

  ./bin/sweep/email.sh                             compose and record; sends nothing
  TEST_EMAIL=you@example.org ./bin/sweep/email.sh test
                                                   send, all of it to that one address
  ./bin/sweep/email.sh execute                     send, to the users themselves
  ./bin/sweep/email.sh execute --notify wasteful   warnings, and stored cancellations
  ./bin/sweep/email.sh dry-run --run 3             any further argument reaches sgpu sweep run

Who may be written to is [mail.only] and [mail.never] in that file, a separate list
from the kill stage's, which is why the two stages read two files. What the notices
are about is [mail] notify. --notify wasteful overrides it for a warning round, which
also reads job_observations, so it reaches jobs no kill stage considered.
Every notify mode, a warning round included, also selects the pending notices about
confirmed cancellations already in the store, such as ones loaded with
sgpu sweep load-actions from earlier history; this release cancels no job itself.
Such a notice says the job was canceled and goes out on its own, apart from the rest.
Whether to send is the mode word above.

test really sends. Every notice goes to TEST_EMAIL and the record says planned, not
done, so the rehearsal can be run again: a done notice excludes its job for good,
and a rehearsal must not use up a real user's notice.

Every flag the round itself takes:  sgpu sweep run --help
USAGE
}

MODE=dry-run
case "${1-}" in
    dry-run|test|execute) MODE=$1; shift ;;
    -h|--help) usage; exit 0 ;;
    ""|-*) ;;
    *) echo "email.sh: $1 is not a mode. Use dry-run (the default), test or execute." >&2
       exit 2 ;;
esac

if [ "$MODE" = test ]; then
    if [ -z "${TEST_EMAIL:-}" ]; then
        echo "email.sh: test sends for real, every notice to one address. Set TEST_EMAIL" >&2
        echo "          to the address that may receive them:" >&2
        echo "          TEST_EMAIL=you@example.org $0 test" >&2
        exit 2
    fi
    export SGPU_SWEEP_MAIL_TEST_EMAIL="$TEST_EMAIL"
fi

. "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh" || exit 1

CONFIG="${SGPU_SWEEP_EMAIL_CONFIG:-$SGPU_ROOT/configfiles/sweep-email.toml}"

echo "### sgpu sweep run --email $MODE   [$CONFIG]"
exec "${SWEEP[@]}" run --config "$CONFIG" --email "$MODE" "$@"
