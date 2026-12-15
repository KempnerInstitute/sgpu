#!/bin/bash
set -uo pipefail

STARTED=$(date +%s)
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/env.sh" || exit 1

usage() {
    echo "usage: backfill.sh <parts.tsv> <index> [--for DUR] [--only-partition NAME]..." >&2
    echo "       backfill.sh <YYYY-MM> <slice>  [--for DUR] [--only-partition NAME]..." >&2
    exit 2
}

FIRST="${1:-}"
SECOND="${2:-}"
if [ -z "$FIRST" ] || [ -z "$SECOND" ]; then usage; fi
shift 2

FOR=""
ONLY_PARTITION=()
while [ $# -gt 0 ]; do
    case "$1" in
        --for) FOR="${2:?--for needs a duration}"; shift 2 ;;
        --only-partition)
            ONLY_PARTITION+=("${2:?--only-partition needs a partition name}"); shift 2 ;;
        *) usage ;;
    esac
done

DEADLINE=""
if [ -n "$FOR" ]; then
    if [[ ! "$FOR" =~ ^([0-9]+)([smhd])$ ]] || [ $(( 10#${BASH_REMATCH[1]} )) -eq 0 ]; then
        echo "backfill.sh: --for $FOR is not a duration above 0;" \
             "give a count and a unit, such as 90m or 2h" >&2
        exit 2
    fi
    case "${BASH_REMATCH[2]}" in
        s) unit=1 ;;
        m) unit=60 ;;
        h) unit=3600 ;;
        d) unit=86400 ;;
    esac
    DEADLINE=$(( STARTED + 10#${BASH_REMATCH[1]} * unit ))
fi

if [ -f "$FIRST" ]; then
    LINE=$(awk -F'\t' -v want="$SECOND" '$1 == want {print; exit}' "$FIRST")
    if [ -z "$LINE" ]; then
        echo "backfill.sh: $FIRST has no row for index $SECOND" >&2
        exit 1
    fi
    MONTH=$(cut -f2 <<<"$LINE")
    SLICE=$(cut -f3 <<<"$LINE")
    OUT=$(cut -f4 <<<"$LINE")
else
    MONTH="$FIRST"
    SLICE="$SECOND"
    OUT="$SGPU_STORE_PARTS/$(printf '%02d' "$SLICE")-$MONTH-$SLICE.sqlite3"
fi

mkdir -p "$(dirname -- "$OUT")" || exit 1

SCONTROL_TIMEOUT="${SCONTROL_TIMEOUT:-30}"
if [ -n "${SLURM_JOB_ID:-}" ]; then
    ends=$(SLURM_TIME_FORMAT=standard timeout -k 5 "$SCONTROL_TIMEOUT" scontrol show job "$SLURM_JOB_ID" 2>/dev/null \
           | tr ' ' '\n' | awk -F= '$1=="EndTime"{print $2; exit}')
    ends_at=""
    [ -n "$ends" ] && ends_at=$(date -d "$ends" +%s 2>/dev/null)
    if [[ "$ends_at" =~ ^[0-9]+$ ]]; then
        remaining=$(( ends_at - $(date +%s) ))
        margin=$(( remaining / 10 ))
        [ "$margin" -lt 300 ] && margin=300
        [ "$margin" -gt 1800 ] && margin=1800
        wall=$(( ends_at - margin ))
        if [ -z "$DEADLINE" ] || [ "$wall" -lt "$DEADLINE" ]; then
            echo "note  : stopping ${margin}s before this job ends at $ends"
            DEADLINE="$wall"
        fi
    else
        echo "note  : scontrol gave no end time for job $SLURM_JOB_ID within" \
             "${SCONTROL_TIMEOUT}s; the budget is ${FOR:-unlimited}"
    fi
fi

STAGGER="${STAGGER:-15}"
wait_for=0
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ] && [ "$STAGGER" -gt 0 ] 2>/dev/null; then
    wait_for=$(( (SLURM_ARRAY_TASK_ID % 12) * STAGGER ))
fi
OUT_OF_TIME=""
if [ -n "$DEADLINE" ] && [ $(( DEADLINE - $(date +%s) - wait_for )) -lt 60 ]; then
    OUT_OF_TIME=1
elif [ "$wait_for" -gt 0 ]; then
    echo "stagger: sleeping ${wait_for}s so the sacct calls do not arrive together"
    sleep "$wait_for"
fi
if [ -z "$OUT_OF_TIME" ] && [ -n "$DEADLINE" ]; then
    left=$(( DEADLINE - $(date +%s) ))
    if [ "$left" -lt 60 ]; then
        OUT_OF_TIME=1
    else
        FOR="${left}s"
    fi
fi

echo "host  : $(hostname)"
echo "task  : ${SLURM_ARRAY_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}"
echo "month : $MONTH  slice $SLICE"
echo "out   : $OUT"
echo "for   : ${FOR:-<until done>}"
echo "began : $(date -Is)"
echo

SACCT_TIMEOUT="${SACCT_TIMEOUT:-600}"

if [ -n "$OUT_OF_TIME" ]; then
    echo "stop  : under 60s of the budget would be left after setup and the stagger;" \
         "nothing collected"
    status=$STOPPED_EARLY
else
    ARGS=(--month "$MONTH" --slice "$SLICE" --out "$OUT" --sacct-timeout "$SACCT_TIMEOUT")
    if [ -n "$FOR" ]; then ARGS+=(--for "$FOR"); fi
    for _part in ${ONLY_PARTITION[@]+"${ONLY_PARTITION[@]}"}; do ARGS+=(--partition "$_part"); done
    "${STORE[@]}" collect "${ARGS[@]}"
    status=$?
fi

echo
echo "ended : $(date -Is)"
echo "size  : $(du -h "$OUT" 2>/dev/null | cut -f1 || echo '(no file)')"
echo "done  : $([ -e "$OUT.done" ] && echo "$OUT.done" || echo '<not marked: exit '"$status"'>')"

if [ "$status" -eq "$STOPPED_EARLY" ]; then
    echo "note  : stopped at the wall with work left; reporting success so the next pass runs"
    exit 0
fi
exit "$status"
