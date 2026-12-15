#!/bin/bash
set -uo pipefail

. "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh" || exit 1

for attempt in 1 2 3; do
    timeout -k 10 240 "${SWEEP[@]}" preflight && break
    [ "$attempt" -eq 3 ] && {
        echo "sweep_run.sh: preflight refused 3 times (above). Nothing swept, decided or sent." >&2
        exit 1; }
    echo "sweep_run.sh: preflight failed; retrying in 60s (attempt $attempt of 3)." >&2
    sleep 60
done

status=0
stage() { echo; echo "### sgpu sweep run $*"; "${SWEEP[@]}" run "$@" || status=1; }

names=$(IFS=,; echo "$*")
stage --sweep "$names"

[ "$status" -eq 0 ] || echo "sweep_run.sh: a stage FAILED above; exit $status" >&2
exit "$status"
