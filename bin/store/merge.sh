#!/bin/bash
set -uo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/env.sh" || exit 1

PARTS="${PARTS:-$SGPU_STORE_PARTS}"

if [ "$#" -gt 0 ]; then
    MONTHS=("$@")
else
    MONTHS=()
    cursor=$(date -u -d "@$(( $(date -u +%s) - 210 * 86400 ))" +%Y-%m-01)
    last=$(date -u +%Y-%m-01)
    while :; do
        MONTHS+=("$(date -u -d "$cursor" +%Y-%m)")
        [ "$cursor" = "$last" ] && break
        cursor=$(date -u -d "$cursor +1 month" +%Y-%m-01)
    done
fi

SACCT_TIMEOUT="${SACCT_TIMEOUT:-400}"

echo "host   : $(hostname)"
echo "job    : ${SLURM_JOB_ID:-<none, running by hand>}"
echo "parts  : $PARTS"
echo "months : ${MONTHS[*]}"
echo "began  : $(date -Is)"
echo

echo "======== MERGE $(date -Is) ========"
"${STORE[@]}" merge --parts "$PARTS"
status=$?
echo "merge exit: $status"

if [ "$status" -ne 0 ]; then
    echo
    echo "merge.sh: the merge did not finish cleanly, so the refresh is NOT run: it would report"
    echo "          success for months the fold never reached. Fix the merge and run this again;"
    echo "          both halves are idempotent."
    exit "$status"
fi

echo
echo "======== REFRESH $(date -Is) ========"
failed=0
for month in "${MONTHS[@]}"; do
    echo "=== $month ==="
    "${STORE[@]}" refresh-identity --month "$month" --sacct-timeout "$SACCT_TIMEOUT" \
        || { echo "  FAILED: $month"; failed=$(( failed + 1 )); }
done

echo
echo "ended  : $(date -Is)"
if [ "$failed" -gt 0 ]; then
    echo "merge.sh: $failed month(s) could not be refreshed. The merge stands; re-run this to"
    echo "          retry them. refresh-identity reports 'already current' for what it need"
    echo "          not touch."
    exit 1
fi
echo "merge.sh: folded and refreshed"
