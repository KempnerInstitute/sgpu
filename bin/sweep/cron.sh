#!/bin/bash
set -uo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

ROUND=sweep_run.sh
case "${1-}" in
    *.sh) ROUND=$1; shift ;;
esac
[ -x "$HERE/$ROUND" ] || { echo "cron.sh: no executable $ROUND beside me" >&2; exit 2; }

DAY=$(date +%F)
NOW=$(date -Is)
JOB=${SLURM_JOB_ID:-nojob}

exec 9>&1
SLURM_LOG=$(readlink -f /proc/self/fd/9 2>/dev/null) || SLURM_LOG=""
exec 9>&-

if [ -f "$SLURM_LOG" ]; then
    LOG="$(dirname -- "$SLURM_LOG")/sgpu-sweep-cron-$DAY-$JOB.out"

    echo "$NOW  job $JOB  ->  $LOG"

    {
        echo
        echo "======== $ROUND $NOW  job $JOB  partitions [${*:-every one sweep.toml lists}] ========"
    } >>"$LOG"

    exec "$HERE/$ROUND" "$@" >>"$LOG" 2>&1
fi

echo "cron.sh: stdout is not a file, so the round runs undated, on this terminal." >&2
exec "$HERE/$ROUND" "$@"
