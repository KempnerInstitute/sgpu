#!/bin/bash
set -uo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/env.sh" || exit 1

SINCE="${SINCE:-auto}"
COLLECT_FOR="${COLLECT_FOR:-}"
COLLECT_ARGS=(--since "$SINCE")
[ -z "$COLLECT_FOR" ] || COLLECT_ARGS+=(--for "$COLLECT_FOR")

REPLICATE="${REPLICATE:-1}"
REPLICATE_TIMEOUT="${REPLICATE_TIMEOUT:-1800}"
TOUCH_TIMEOUT="${TOUCH_TIMEOUT:-300}"
SNAPSHOT_MARGIN=300
KILL_AFTER=60

snapshot_timeout() {
    local outer=$1 margin=$SNAPSHOT_MARGIN
    [ $((outer / 4)) -lt "$margin" ] && margin=$((outer / 4))
    echo $((outer - margin))
}

replicate() {
    [ "$REPLICATE" = "1" ] || { echo "cron_store.sh: replication off (REPLICATE=$REPLICATE)"; return 0; }
    case "$REPLICATE_TIMEOUT" in
        ''|*[!0-9]*)
            echo "cron_store.sh: REPLICATE_TIMEOUT must be whole seconds, not '$REPLICATE_TIMEOUT'; nothing was copied, the collect stands"
            return 0 ;;
    esac
    local outer=$((10#$REPLICATE_TIMEOUT))
    if [ "$outer" -lt 1 ]; then
        echo "cron_store.sh: REPLICATE_TIMEOUT must be above 0; nothing was copied, the collect stands"
        return 0
    fi
    local inner
    inner=$(snapshot_timeout "$outer")
    echo "-------- replicate $(date +%H:%M:%S), each snapshot gives up after ${inner}s --------"
    timeout -k "$KILL_AFTER" "$outer" "${STORE[@]}" backup --timeout "$inner" \
        || echo "cron_store.sh: archive copy did not finish (status $?); the collect stands"
    timeout -k "$KILL_AFTER" "$outer" "$SGPU_CMD" sweep replicate --timeout "$inner" \
        || echo "cron_store.sh: sweep copy did not finish (status $?); the collect stands"
    timeout -k "$KILL_AFTER" "$TOUCH_TIMEOUT" "${STORE[@]}" backup --touch-only \
        || echo "cron_store.sh: could not refresh the copy dates (status $?); the collect stands"
}

DAY=$(date +%F)
NOW=$(date -Is)
JOB=${SLURM_JOB_ID:-nojob}

exec 9>&1
SLURM_LOG=$(readlink -f /proc/self/fd/9 2>/dev/null) || SLURM_LOG=""
exec 9>&-

if [ -f "$SLURM_LOG" ]; then
    LOG="$(dirname -- "$SLURM_LOG")/sgpu-store-cron-$DAY-$JOB.out"

    echo "$NOW  job $JOB  ->  $LOG"

    {
        echo
        echo "======== round $NOW  job $JOB  since $SINCE ========"
    } >>"$LOG"

    "${STORE[@]}" collect "${COLLECT_ARGS[@]}" >>"$LOG" 2>&1
    status=$?
    replicate >>"$LOG" 2>&1
    exit $status
fi

echo "cron_store.sh: stdout is not a file, so the collect runs undated, on this terminal." >&2
"${STORE[@]}" collect "${COLLECT_ARGS[@]}"
status=$?
replicate
exit $status
