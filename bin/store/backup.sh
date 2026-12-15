#!/bin/bash
set -uo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/env.sh" || exit 1

echo "host   : $(hostname)"
echo "job    : ${SLURM_JOB_ID:-<none, running by hand>}"
echo "began  : $(date -Is)"
echo

"${STORE[@]}" backup "$@"
status=$?

echo
echo "ended  : $(date -Is)"
if [ "$status" -ne 0 ]; then
    echo "backup.sh: at least one shard was not copied, or its copy did not verify. Such a"
    echo "           shard keeps its previous copy, and a re-run copies it again."
fi
exit "$status"
