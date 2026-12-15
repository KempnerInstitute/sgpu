#!/bin/bash
set -uo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/env.sh" || exit 1

usage() {
    cat <<'USAGE'
Usage: refresh.sh [YYYY-MM ...]

Fill identity columns on runs the archive already holds, from sacct alone. With no
months it refreshes every month that overlaps the last 180 days. How long accounting
keeps jobs is set per site (PurgeJobAfter in slurmdbd.conf); to reach further back,
name the older months, as far back as sacct still holds their jobs.

  ./bin/store/refresh.sh 2026-07 [2026-08 ...]        by hand
  EXTRA=--dry-run ./bin/store/refresh.sh 2026-07      extra sgpu store refresh-identity flags

  sbatch --time=1:00:00 --cpus-per-task=1 --mem=2G \
         --job-name=sgpu-store-refresh \
         --output=<log-dir>/sgpu-store-refresh-%j.out \
         --wrap="/abs/path/to/sgpu/bin/store/refresh.sh"

Add --partition and --account to the sbatch line when your site needs them.

This is for a column added after a run was archived. Fetching every run's metrics
again would take days on a large archive, and the metrics backend has nothing to say
about an account or a QoS anyway. Asking sacct alone, the default months take minutes.

It needs no GPU and one CPU: about one sacct call per week plus an indexed UPDATE
per run. It never touches the metrics backend.

Run it after any merges. The order no longer matters for correctness, since a merge
updates only the columns a part carries, but a merge brings in runs this has not seen.
USAGE
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
esac

if [ "$#" -gt 0 ]; then
    MONTHS=("$@")
else
    MONTHS=()
    cursor=$(date -u -d "@$(( $(date -u +%s) - 180 * 86400 ))" +%Y-%m-01)
    last=$(date -u +%Y-%m-01)
    while :; do
        MONTHS+=("$(date -u -d "$cursor" +%Y-%m)")
        [ "$cursor" = "$last" ] && break
        cursor=$(date -u -d "$cursor +1 month" +%Y-%m-01)
    done
fi

for arg in "${MONTHS[@]}"; do
    case "$arg" in
        [0-9][0-9][0-9][0-9]-[01][0-9]) ;;
        *) echo "refresh.sh: '$arg' is not a month; want YYYY-MM" >&2; exit 2 ;;
    esac
done

echo "host   : $(hostname)"
echo "months : ${MONTHS[*]}"
echo "began  : $(date -Is)"
echo

read -r -a EXTRA_ARGS <<<"${EXTRA:-}"

status=0
for month in "${MONTHS[@]}"; do
    echo "-- $month"
    "${STORE[@]}" refresh-identity --month "$month" "${EXTRA_ARGS[@]}" 2>&1 \
        | sed 's/^/   /' || status=1
done

echo
echo "ended  : $(date -Is)"
exit "$status"
