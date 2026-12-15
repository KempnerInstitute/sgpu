#!/bin/bash
set -uo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
RESOLVE_STORE_PATHS=0
. "$HERE/env.sh" || exit 1
[ -z "${SGPU_DEPLOY_LOCK_FD:-}" ] || exec {SGPU_DEPLOY_LOCK_FD}<&-

usage() {
    cat <<'USAGE'
Usage: fslatency.sh [--dry-run] [--summary [--since DUR]]

How each filesystem is behaving, sampled often enough to catch an intermittent
fault. Every directory in FS_PROBE_PATHS gets five probes, and each probe appends
one row to FSLATENCY_CSV.

  FS_PROBE_PATHS="/path/one /path/two" ./bin/store/fslatency.sh
                                               one sweep, appended to the CSV
  ./bin/store/fslatency.sh --dry-run           print the plan; create, remove,
                                               probe and write nothing
  ./bin/store/fslatency.sh --summary --since 24h
                                               count, median, p95, max and failures

--since keeps the rows of the last DUR, a whole number followed by s, m, h or d,
such as 24h or 7d. Any other DUR, or none, is refused with exit status 2.

The probes are stat, flock, posix (fcntl byte-range locks, the API SQLite uses),
sqlite (a locked write transaction) and bulk (10 MiB written and synced). Each one
writes only inside a .fsprobe-<host>-<pid> directory under the path it is given,
so name the directory that holds an archive, never the archive directory itself.

A hang is the measurement. A probe that misses PROBE_TIMEOUT (20 seconds unless
set) is recorded as timeout and abandoned rather than waited on, because a task
stuck on a stalled mount can ignore even SIGKILL; each probe runs in a process
group of its own, and SIGKILL goes to the whole group. All the work on one path,
with its directory check and the removal of stale probe directories, runs in a
session of its own and is abandoned after 6 times PROBE_TIMEOUT: every process in
the session is sent SIGTERM, and SIGKILL 2 seconds later, but none is waited on,
the temporary files of its probes are removed, and each probe it did not finish is
recorded as timeout. A sweep therefore takes at most 6 times PROBE_TIMEOUT plus 2
seconds for each path, plus a few seconds; give its job that much time. When the
sweep itself gets SIGTERM, SIGINT or SIGHUP, it stops the work on the path under
way the same way, removes that path's temporary files, and exits 143, 130 or 129
without appending that path's rows. Writing
FSLATENCY_CSV and the temporary files in TMPDIR is outside that bound, so keep
both off the filesystems being probed.

The sweep exits 1, without its wrote line, when it cannot write the header of
FSLATENCY_CSV, a temporary file in TMPDIR, or the rows of a path. A header it
cannot write stops it before any probe. Rows it measured but could not append
stay in TMPDIR, and it names the file.

FS_PROBE_PATHS has no default: list the directories to measure, separated by
spaces. Each word is expanded as a shell wildcard pattern, so /scratch/lab* names
every directory that matches it, and a word that matches nothing is used as
written. A path that holds a line break is not measured, since one row of the CSV
cannot hold it, and the sweep then exits 1. docs/deployment.md has a scrontab
entry for this script.
USAGE
}

PROBES=(stat flock posix sqlite bulk)
PATH_TIMEOUT=$(( (${#PROBES[@]} + 1) * PROBE_TIMEOUT ))
STOP_GRACE=2
PATH_BOUND=$(( PATH_TIMEOUT + STOP_GRACE ))
DRY_RUN=0
SUMMARY=0
SINCE=""

while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY_RUN=1 ;;
        --summary) SUMMARY=1 ;;
        --since)
            case "${2:-}" in
                ""|-*)
                    echo "fslatency.sh: --since needs a duration after it, such as 24h or 7d" >&2
                    exit 2 ;;
            esac
            SINCE=$2
            shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "fslatency.sh: unknown argument $1" >&2; exit 2 ;;
    esac
    shift
done

PROBE="$HERE/fs_probe.py"
[ -f "$PROBE" ] || { echo "fslatency.sh: no $PROBE" >&2; exit 1; }

if [ "$SUMMARY" = 1 ]; then
    exec "$SGPU_PYTHON" "$PROBE" --summary --csv "$FSLATENCY_CSV" ${SINCE:+--since "$SINCE"}
fi

PROBE_PATHS=()
for path in $FS_PROBE_PATHS; do
    PROBE_PATHS+=("$path")
done
if [ "${#PROBE_PATHS[@]}" -eq 0 ]; then
    echo "fslatency.sh: FS_PROBE_PATHS is empty, so there is nothing to measure. Set it to" >&2
    echo "              the directories to probe, separated by spaces, for example:" >&2
    echo "              FS_PROBE_PATHS=\"/path/one /path/two\" $0" >&2
    exit 2
fi

if [ "$DRY_RUN" = 0 ]; then
    mkdir -p "$(dirname "$FSLATENCY_CSV")" || exit 1
    if [ ! -s "$FSLATENCY_CSV" ] && ! "$SGPU_PYTHON" "$PROBE" --header >> "$FSLATENCY_CSV"; then
        echo "fslatency.sh: could not write the header of $FSLATENCY_CSV, so nothing was measured" >&2
        exit 1
    fi
fi

echo "host   : $(hostname)"
echo "job    : ${SLURM_JOB_ID:-<none, running by hand>}"
echo "began  : $(date -Is)"
echo "bound  : ${PROBE_TIMEOUT}s per probe, ${PATH_BOUND}s per path, at most $(( ${#PROBE_PATHS[@]} * PATH_BOUND ))s for ${#PROBE_PATHS[@]} path(s)"

sweep_stale() {
    local where="$1" dir pid
    for dir in "$where"/.fsprobe-$(hostname -s)-*; do
        [ -d "$dir" ] || continue
        pid="${dir##*-}"
        case "$pid" in ''|*[!0-9]*) continue ;; esac
        kill -0 "$pid" 2>/dev/null && continue
        if [ "$DRY_RUN" = 1 ]; then
            echo "would remove $dir"
        else
            timeout -k 2 5 rm -rf "$dir" 2>/dev/null
        fi
    done
}

csv_row() {
    local field q='"' sep=""
    for field in "$@"; do
        case "$field" in
            *[,\"]*|*$'\n'*|*$'\r'*) field="$q${field//$q/$q$q}$q" ;;
        esac
        printf '%s%s' "$sep" "$field"
        sep=,
    done
    printf '\n'
}

measure_path() {
    local path="$1" scratch="$2" probe out child waited row fstype=""
    shift 2
    if [ ! -d "$path" ]; then
        echo "fslatency.sh: no $path; skipped" >&2
        return
    fi
    sweep_stale "$path"
    if [ "$DRY_RUN" = 1 ]; then
        echo "would run $* in $path/.fsprobe-$(hostname -s)-<pid>"
        return
    fi
    for probe in "$@"; do
        if ! out=$(mktemp "$scratch.$probe.XXXXXX"); then
            echo "fslatency.sh: could not create a temporary file in ${TMPDIR:-/tmp}, so the $probe probe of $path and those after it did not run" >&2
            return 1
        fi
        set -m
        "$SGPU_PYTHON" "$PROBE" --path "$path" --probe "$probe" >"$out" 2>/dev/null &
        child=$!
        set +m
        disown "$child"

        waited=0
        while kill -0 "$child" 2>/dev/null && [ "$waited" -lt "$PROBE_TIMEOUT" ]; do
            sleep 1
            waited=$((waited + 1))
        done

        row=""
        if kill -0 "$child" 2>/dev/null; then
            kill -KILL -- "-$child" "$child" 2>/dev/null
        else
            row=$(cat "$out" 2>/dev/null)
        fi
        rm -f "$out"

        if [ -z "$row" ]; then
            [ -n "$fstype" ] || fstype=$(timeout -k 2 5 stat -f -c %T "$path" 2>/dev/null || echo "?")
            row=$(csv_row "$(date -Is)" "$(hostname -s)" "${SLURM_JOB_ID:-}" "$path" "$fstype" \
                "$probe" "$PROBE_TIMEOUT" "timeout")
        fi
        echo "$row" >&3 || return 1
    done
}

stop_session() {
    local session="$1" waited=0
    disown "$session" 2>/dev/null
    kill -TERM "$session" 2>/dev/null
    pkill -TERM -s "$session"
    while pgrep -s "$session" >/dev/null && [ "$waited" -lt "$STOP_GRACE" ]; do
        sleep 1
        waited=$((waited + 1))
    done
    pkill -KILL -s "$session"
}

export -f csv_row sweep_stale measure_path
export PROBE DRY_RUN

worker=""
pending=""
stop_on_signal() {
    trap - HUP INT TERM
    [ -n "$worker" ] && stop_session "$worker"
    [ -n "$pending" ] && rm -f -- "$pending" "$pending".*
    exit "$1"
}
trap 'stop_on_signal 129' HUP
trap 'stop_on_signal 130' INT
trap 'stop_on_signal 143' TERM

FAILED=0
for path in "${PROBE_PATHS[@]}"; do
    case "$path" in
        *$'\n'*|*$'\r'*)
            printf 'fslatency.sh: %q holds a line break, which one row of the CSV cannot hold; not measured\n' \
                "$path" >&2
            FAILED=1
            continue
            ;;
    esac
    rows=/dev/null
    if [ "$DRY_RUN" = 0 ] && ! rows=$(mktemp "${TMPDIR:-/tmp}/fsrows.XXXXXX"); then
        echo "fslatency.sh: could not create a staging file in ${TMPDIR:-/tmp}, so $path was not measured" >&2
        FAILED=1
        continue
    fi
    [ "$DRY_RUN" = 1 ] || pending=$rows
    setsid "$BASH" -c 'set -uo pipefail; measure_path "$@"' fslatency.sh "$path" "$rows" "${PROBES[@]}" \
        3>>"$rows" </dev/null &
    worker=$!

    waited=0
    while kill -0 "$worker" 2>/dev/null && [ "$waited" -lt "$PATH_TIMEOUT" ]; do
        sleep 1
        waited=$((waited + 1))
    done

    abandoned=0
    if kill -0 "$worker" 2>/dev/null; then
        stop_session "$worker"
        abandoned=1
        echo "fslatency.sh: $path did not finish within ${PATH_TIMEOUT}s; abandoned" >&2
    elif ! wait "$worker"; then
        FAILED=1
    fi
    worker=""
    if [ "$DRY_RUN" = 1 ]; then
        continue
    fi
    if [ "$abandoned" = 1 ]; then
        rm -f -- "$rows".*
        recorded=$(( $(wc -l < "$rows") ))
        for probe in "${PROBES[@]:recorded}"; do
            csv_row "$(date -Is)" "$(hostname -s)" "${SLURM_JOB_ID:-}" "$path" "?" "$probe" \
                "$PROBE_TIMEOUT" "timeout" >> "$rows" || FAILED=1
        done
    fi
    while IFS= read -r row; do
        echo "  $row"
    done < "$rows"
    if cat "$rows" >> "$FSLATENCY_CSV"; then
        rm -f "$rows"
    else
        echo "fslatency.sh: could not append the rows of $path to $FSLATENCY_CSV; they are kept in $rows" >&2
        FAILED=1
    fi
    pending=""
done

echo "ended  : $(date -Is)"
if [ "$DRY_RUN" = 1 ]; then
    echo "dry run: nothing was created, removed, probed or written; a sweep appends to $FSLATENCY_CSV"
elif [ "$FAILED" = 1 ]; then
    echo "fslatency.sh: not every probe reached $FSLATENCY_CSV; see the messages above" >&2
    exit 1
else
    echo "wrote  : $FSLATENCY_CSV"
fi
