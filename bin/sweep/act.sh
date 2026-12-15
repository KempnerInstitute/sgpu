#!/bin/bash
set -uo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

rehearsal_address="${TEST_EMAIL:-}"
unset TEST_EMAIL
if [ -z "$rehearsal_address" ]; then
    echo "act.sh: TEST_EMAIL is not set. The notify stage runs in test mode, which really" >&2
    echo "        sends every notice to that one address. Name the address that may" >&2
    echo "        receive them, for example:" >&2
    echo "        TEST_EMAIL=you@example.org $0 [partition ...]" >&2
    exit 2
fi

status=0
"$HERE/sweep_run.sh" "$@" || status=1
"$HERE/enforce.sh" || status=1
TEST_EMAIL="$rehearsal_address" "$HERE/email.sh" test || status=1
exit "$status"
