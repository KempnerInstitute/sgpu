#!/bin/bash
set -uo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/env.sh" || exit 1

usage() {
    cat <<'USAGE'
Usage: submit.sh [YYYY-MM ...]

Backfill the archive as one Slurm job array, one task per slice of a month. This is
the only store script that calls sbatch.

With no months it backfills every month that overlaps the last 180 days. How long
accounting keeps jobs is set per site (PurgeJobAfter in slurmdbd.conf); to reach
further back, name the older months, as far back as sacct still holds their jobs.

  ./bin/store/submit.sh                          every month overlapping the last 180 days
  ./bin/store/submit.sh 2026-07 2026-08          just these
  CONCURRENCY=10 ./bin/store/submit.sh           ten slices at once instead of no limit
  PARTITION=<partition> TIME=12:00:00 ./bin/store/submit.sh 2026-02
  ONLY_PARTITION=<gpu-partition> ./bin/store/submit.sh 2026-03
                                                 collect that partition and no other
  AFTER=<jobid> TASKS=31 PASSES=9 ./bin/store/submit.sh
                                                 more passes behind a running array
  DRY=1 ./bin/store/submit.sh                    print the plan, submit nothing

Every slice is independent because every slice writes its own part file: SQLite
without locking can be corrupted by two writers on one file. Nothing waits for
anything else; sgpu store merge folds the parts into the monthly shards afterwards.

One array rather than many submissions gives one job id to watch and one to cancel,
and each array task is still an independent job that can be canceled or requeued
on its own. Slurm cannot pass a different argument to each array task, so the
mapping from task index to slice goes in a manifest that each task reads its own
line of. Reuse a manifest to split one backfill across partitions; a second
manifest would give the same indexes to other weeks:

  MANIFEST=<manifest> TASKS=1-5 PARTITION=<one> ./bin/store/submit.sh
  MANIFEST=<manifest> TASKS=6-34 PARTITION=<other> ./bin/store/submit.sh

Concurrency is unlimited by default. The one shared service is slurmdbd, which
each task asks for a week of jobs as it starts, so backfill.sh staggers its start
by task id. Each task stops cleanly before its time limit, and PASSES queues more
passes over the same slices to pick up where the previous one stopped: a whole
number from 1 to 100, and 1 when unset or empty.

PARTITION and ACCOUNT default to SGPU_SLURM_PARTITION and SGPU_SLURM_ACCOUNT, and
each flag is left out when its value is empty, so Slurm uses its own default.
docs/deployment.md describes every variable this script reads.
USAGE
}

case "${1:-}" in
    -h|--help)
        usage
        exit 0
        ;;
esac

for arg in "$@"; do
    case "$arg" in
        [0-9][0-9][0-9][0-9]-[01][0-9]) ;;
        *)
            echo "submit.sh: '$arg' is not a month; want YYYY-MM, for example 2026-07" >&2
            echo "usage: submit.sh [YYYY-MM ...]      (--help for the rest)" >&2
            exit 2
            ;;
    esac
done

shell_words() {
    local word q="'" e="'\\''" sep=""
    for word in "$@"; do
        printf "%s'%s'" "$sep" "${word//$q/$e}"
        sep=" "
    done
}

PARTITION="${PARTITION:-${SGPU_SLURM_PARTITION:-}}"
TIME="${TIME:-12:00:00}"

ONLY_PARTITION="${ONLY_PARTITION:-}"
ONLY_ARGS=""
read -ra _only_parts <<<"$ONLY_PARTITION"
for _part in ${_only_parts[@]+"${_only_parts[@]}"}; do
    ONLY_ARGS="$ONLY_ARGS --only-partition $(shell_words "$_part")"
done

ACCOUNT="${ACCOUNT:-${SGPU_SLURM_ACCOUNT:-}}"
CPUS=2
MEM="4G"
JOB_NAME="${JOB_NAME:-sgpu-store-backfill}"
CONCURRENCY="${CONCURRENCY:-}"

PASSES="${PASSES:-1}"
MAX_PASSES=100
if [[ ! "$PASSES" =~ ^[1-9][0-9]{0,2}$ ]] || [ "$PASSES" -gt "$MAX_PASSES" ]; then
    echo "submit.sh: PASSES=$PASSES is not a number of passes; give a whole number from 1 to $MAX_PASSES" >&2
    exit 2
fi

JOB_FORM='^([1-9][0-9]*)(;([[:alnum:]][[:alnum:]_.-]*))?$'
AFTER_ID=""
cluster=""
if [ -n "${AFTER:-}" ]; then
    if [[ ! "$AFTER" =~ $JOB_FORM ]]; then
        echo "submit.sh: AFTER=$AFTER is not a job id with an optional ;cluster, the way sbatch --parsable" \
             "prints one, such as 12345 or '12345;clusterA'" >&2
        exit 2
    fi
    AFTER_ID=${BASH_REMATCH[1]}
    cluster=${BASH_REMATCH[3]}
fi

if [[ "$TIME" =~ ^([0-9]{1,9})-([0-9]{1,9})(:([0-9]{1,9})(:([0-9]{1,9}))?)?$ ]]; then
    TIME_SECONDS=$(( 10#${BASH_REMATCH[1]} * 86400 + 10#${BASH_REMATCH[2]} * 3600
                     + 10#${BASH_REMATCH[4]:-0} * 60 + 10#${BASH_REMATCH[6]:-0} ))
elif [[ "$TIME" =~ ^([0-9]{1,9})(:([0-9]{1,9})(:([0-9]{1,9}))?)?$ ]]; then
    if [ -n "${BASH_REMATCH[5]:-}" ]; then
        TIME_SECONDS=$(( 10#${BASH_REMATCH[1]} * 3600 + 10#${BASH_REMATCH[3]} * 60
                         + 10#${BASH_REMATCH[5]} ))
    else
        TIME_SECONDS=$(( 10#${BASH_REMATCH[1]} * 60 + 10#${BASH_REMATCH[3]:-0} ))
    fi
else
    echo "submit.sh: TIME=$TIME is not a time limit this script can read; give minutes," \
         "minutes:seconds, hours:minutes:seconds, days-hours, days-hours:minutes or" \
         "days-hours:minutes:seconds, such as 12:00:00 or 1-00:00" >&2
    exit 2
fi
if [ "$TIME_SECONDS" -eq 0 ]; then
    echo "submit.sh: TIME=$TIME asks Slurm for no time limit, which leaves no deadline to stop" \
         "before; give a limit, such as 12:00:00" >&2
    exit 2
fi
MARGIN=$(( TIME_SECONDS / 10 ))
[ "$MARGIN" -lt 300 ] && MARGIN=300
[ "$MARGIN" -gt 1800 ] && MARGIN=1800
FOR_SECONDS=$(( TIME_SECONDS - MARGIN ))
if [ "$FOR_SECONDS" -lt 60 ]; then
    echo "submit.sh: TIME=$TIME leaves no room to work after a ${MARGIN}s margin" >&2
    exit 2
fi
FOR="$(( FOR_SECONDS / 60 ))m"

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

STAMP=$(date -u +%Y-%m-%dT%H%M%SZ)
LOGS="${SGPU_SLURM_LOGS:-$BACKFILL_DIR/logs}"
PARTS="$SGPU_STORE_PARTS"
if [ -z "$PARTS" ]; then
    echo "submit.sh: no parts directory: 'sgpu store config path parts' answered nothing" >&2
    echo "  set [store] parts_to in store.toml, or export SGPU_STORE_PARTS" >&2
    exit 2
fi
mkdir -p "$LOGS" "$PARTS" || exit 1

SCRATCH=()
cleanup() { [ "${#SCRATCH[@]}" -gt 0 ] && rm -rf "${SCRATCH[@]}"; }
trap cleanup EXIT

if [ -n "${DRY:-}" ]; then
    SNAP=$(mktemp -d) || exit 1
    SCRATCH+=("$SNAP")
else
    mkdir -p "$BACKFILL_DIR" || exit 1
    SNAP=$(mktemp -d "$BACKFILL_DIR/submit-$STAMP.XXXXXX") || exit 1
fi
SOURCE_ENV=". $(shell_words "$HERE/env.sh") || exit 1"
SOURCE_ENV="$SOURCE_ENV" awk '/^\. "\$HERE\/env\.sh"/ { print ENVIRON["SOURCE_ENV"]; next } { print }' \
    "$HERE/backfill.sh" > "$SNAP/backfill.sh" || exit 1
chmod +x "$SNAP/backfill.sh" || exit 1
if ! grep -qxF -- "$SOURCE_ENV" "$SNAP/backfill.sh"; then
    echo "submit.sh: could not point the snapshot at $HERE/env.sh; refusing to submit" >&2
    exit 1
fi
bash -n "$SNAP/backfill.sh" || {
    echo "submit.sh: the snapshot does not parse; refusing to submit" >&2
    exit 1
}

if [ -n "${MANIFEST:-}" ]; then
    if [ ! -f "$MANIFEST" ]; then
        echo "submit.sh: MANIFEST=$MANIFEST does not exist" >&2
        exit 1
    fi
    index=$(wc -l < "$MANIFEST")
    echo "reusing     : $MANIFEST ($index slice(s))"
else
    MANIFEST="$SNAP/parts.tsv"
    index=0
    : > "$MANIFEST"
    for month in "${MONTHS[@]}"; do
        count=$("${STORE[@]}" slices "$month" 2>/dev/null) || {
            echo "submit.sh: could not ask how many slices $month has" >&2
            exit 1
        }
        for slice in $(seq 1 "$count"); do
            index=$(( index + 1 ))
            printf '%d\t%s\t%d\t%s\n' "$index" "$month" "$slice" \
                "$PARTS/$(printf '%02d' "$index")-$month-$slice.sqlite3" >> "$MANIFEST"
        done
    done
fi

if [ "$index" -eq 0 ]; then
    echo "submit.sh: no slices to collect" >&2
    exit 1
fi

TASKS="${TASKS:-1-$index}"

echo "slurm       : ${PARTITION:-<default partition>} $TIME ${CPUS}cpu $MEM${ACCOUNT:+ account=$ACCOUNT}"
echo "months      : ${MONTHS[*]}"
echo "tasks       : $TASKS of $index slice(s), ${CONCURRENCY:-no} limit on how many at once"
if [ -n "$AFTER_ID" ]; then
    echo "chained onto: $AFTER_ID${cluster:+ on cluster $cluster}  (first pass waits for that array's matching task)"
fi
echo "each works  : $FOR of a $TIME slot"
echo "collects    : ${ONLY_PARTITION:-every partition in store.toml}"
echo "parts       : $PARTS/<index>-<month>-<slice>.sqlite3"
echo "manifest    : $MANIFEST"
echo "script      : $SNAP/backfill.sh  (frozen copy; editing the tree cannot affect this run)"
echo "logs        : $LOGS/$JOB_NAME-%A_%a.out"
echo

args=(
    ${PARTITION:+--partition="$PARTITION"}
    --time="$TIME" --cpus-per-task="$CPUS" --mem="$MEM"
    ${ACCOUNT:+--account="$ACCOUNT"}
    --job-name="$JOB_NAME" --array="$TASKS${CONCURRENCY:+%$CONCURRENCY}"
    --output="$LOGS/$JOB_NAME-%A_%a.out"
    --wrap="$(shell_words "$SNAP/backfill.sh" "$MANIFEST") \"\$SLURM_ARRAY_TASK_ID\" --for $(shell_words "$FOR")$ONLY_ARGS"
)

if [ -n "${DRY:-}" ]; then
    printf 'sbatch %s\n' "${args[*]}"
    echo
    echo "manifest:"
    sed 's/^/  /' "$MANIFEST"
    exit 0
fi

previous="$AFTER_ID"
submitted=()
for (( pass_number = 1; pass_number <= PASSES; pass_number++ )); do
    pass_args=("${args[@]}")
    [ -n "$cluster" ] && pass_args+=(--clusters="$cluster")
    [ -n "$previous" ] && pass_args+=(--dependency="aftercorr:$previous")
    reply=$(sbatch --parsable "${pass_args[@]}") || exit 1
    if [ -z "$reply" ]; then
        echo "submit.sh: sbatch gave no job id for pass $pass_number/$PASSES, so nothing shows that it" \
             "was submitted; check squeue${cluster:+ -M $cluster} -n $(shell_words "$JOB_NAME") -u \"\$USER\" before" \
             "submitting again" >&2
        exit 1
    fi
    if [[ ! "$reply" =~ $JOB_FORM ]]; then
        echo "submit.sh: sbatch answered '$reply' for pass $pass_number/$PASSES, not a job id with an" \
             "optional ;cluster, so nothing shows which job a later pass or squeue should name;" \
             "check squeue${cluster:+ -M $cluster} -n $(shell_words "$JOB_NAME") -u \"\$USER\" before submitting again" >&2
        exit 1
    fi
    jobid=${BASH_REMATCH[1]}
    landed=${BASH_REMATCH[3]}
    if [ -n "$cluster" ] && [ "$landed" != "$cluster" ]; then
        echo "submit.sh: sbatch put pass $pass_number/$PASSES, array $jobid, on" \
             "${landed:-a cluster it did not name}, not on $cluster, where the job it waits for runs," \
             "so that dependency cannot hold; check squeue${landed:+ -M $landed} -j $jobid" \
             "before submitting again" >&2
        exit 1
    fi
    cluster=$landed
    echo "submitted array $jobid${cluster:+ on cluster $cluster}  pass $pass_number/$PASSES${previous:+  aftercorr:$previous}"
    previous="$jobid"
    submitted+=("$jobid")
done
on=${cluster:+ -M $cluster}
echo
echo "watch  : squeue$on -j $(IFS=,; echo "${submitted[*]}") -o '%.16i %.10T %.11M'"
echo "         tail -f $LOGS/$JOB_NAME-${submitted[0]}_*.out"
echo "cancel : scancel$on ${submitted[*]}   (every pass of this submission)"
if [[ "$TASKS" =~ ^0*([0-9]+) ]]; then
    first_task=${BASH_REMATCH[1]}
    echo "         scancel$on ${submitted[*]/%/_$first_task}   (slice $first_task in every pass)"
fi
echo "merge  : $SGPU_CMD store merge --parts $PARTS"
