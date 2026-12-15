#!/bin/bash
set -uo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/env.sh" || exit 1

PARTITION="${SGPU_SLURM_PARTITION:-}"
ACCOUNT="${SGPU_SLURM_ACCOUNT:-}"
TIME="00:45:00"
CPUS=4
MEM="4G"
JOB_NAME="sgpu-sweep"

shell_words() {
    local word q="'" e="'\\''" sep=""
    for word in "$@"; do
        printf "%s'%s'" "$sep" "${word//$q/$e}"
        sep=" "
    done
}

LOGS="${SGPU_SLURM_LOGS:-$("${SWEEP[@]}" config path output)/logs}" || exit 1
mkdir -p "$LOGS" || exit 1

echo "slurm : ${PARTITION:-<default partition>} $TIME ${CPUS}cpu $MEM${ACCOUNT:+ account=$ACCOUNT}"
echo "args  : ${*:-<none: every partition in sweep.toml>}"
echo "logs  : $LOGS/$JOB_NAME-<jobid>.out"

exec sbatch \
    ${PARTITION:+--partition="$PARTITION"} \
    ${ACCOUNT:+--account="$ACCOUNT"} \
    --time="$TIME" \
    --cpus-per-task="$CPUS" \
    --mem="$MEM" \
    --job-name="$JOB_NAME" \
    --output="$LOGS/%x-%j.out" \
    --wrap="$(shell_words "$HERE/sweep_run.sh" "$@")"
