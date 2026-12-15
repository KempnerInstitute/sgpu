#!/bin/bash
set -uo pipefail

usage() {
    cat <<'USAGE'
Usage: build.sh [--ignore-uncommitted]

Build container/sgpu.sif, or SGPU_SIF, from the files of the checkout's HEAD commit and
nothing else, and label the image with that commit. Outside a Slurm job it freezes the
inputs and submits a job that builds from them; inside one it builds straight away. It
compares every file git archive wrote with the commit, content and mode, and refuses on
any difference, which an export-ignore, export-subst, text, eol or filter attribute can
cause.

It refuses when a file the image is built from, in src/, pyproject.toml, setup.py,
setup.cfg, MANIFEST.in, README.md, LICENSE or container/sgpu.def, has uncommitted
changes or is not tracked, because the image would leave it out. Commit it first, or
give --ignore-uncommitted to build the commit without it.
USAGE
}

UNCOMMITTED=refuse
for arg in "$@"; do
    case "$arg" in
        --ignore-uncommitted) UNCOMMITTED=ignore ;;
        -h|--help) usage; exit 0 ;;
        *) echo "build.sh: unknown argument $arg" >&2; usage >&2; exit 2 ;;
    esac
done

PACKAGED=(src pyproject.toml setup.py setup.cfg MANIFEST.in README.md LICENSE container/sgpu.def)
TAB=$'\t'

if [ -n "${SGPU_FROZEN:-}" ]; then
    HERE=$(dirname -- "$SGPU_FROZEN")
    case "$SGPU_FROZEN/" in
        */../*|*/./*) HERE="" ;;
    esac
    if [ -z "$HERE" ] || [ "${SGPU_FROZEN#/}" = "$SGPU_FROZEN" ] || [ -L "$SGPU_FROZEN" ] \
            || [[ ${SGPU_FROZEN##*/} != .build-?* ]]; then
        echo "build.sh: SGPU_FROZEN=$SGPU_FROZEN is not a directory that build.sh froze:" >&2
        echo "  the full path of a directory container/.build-<time>.<random> in a checkout." >&2
        exit 2
    fi
    if [ ! -f "$SGPU_FROZEN/sgpu.def" ]; then
        echo "build.sh: no frozen definition at $SGPU_FROZEN/sgpu.def" >&2
        echo "  the submit-time copy was removed before the job ran" >&2
        exit 2
    fi
else
    HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
    if [ ! -f "$HERE/sgpu.def" ]; then
        for cand in "${SGPU_REPO:-}/container" "${SLURM_SUBMIT_DIR:-}/container" "${SLURM_SUBMIT_DIR:-}"; do
            if [ -n "${cand#/container}" ] && [ -f "$cand/sgpu.def" ]; then HERE="$cand"; break; fi
        done
    fi
    if [ ! -f "$HERE/sgpu.def" ]; then
        echo "build.sh: cannot find sgpu.def beside this script." >&2
        echo "  Under sbatch the script runs from Slurm's spool, not the checkout." >&2
        echo "  Submit from the checkout, or set SGPU_REPO=/path/to/sgpu." >&2
        exit 2
    fi
fi
HERE=$(cd -- "$HERE" && pwd) || exit 2
REPO=$(dirname "$HERE")
for name in $(compgen -e GIT_); do
    [[ $name == GIT_CONFIG* ]] || unset "$name"
done
GIT_CEILING_DIRECTORIES=$(dirname "$REPO")
export GIT_CEILING_DIRECTORIES
OUT="${SGPU_SIF:-$HERE/sgpu.sif}"
case "$OUT" in
    /*) ;;
    *) OUT="$PWD/$OUT" ;;
esac
export SGPU_SIF="$OUT"
echo "host   : $(hostname)"
echo "began  : $(date -Is)"
echo

paths_unlike_commit() {
    local commit=$1 dir=$2 entry kind perm path i
    local -A want=() have=()
    local -a files=() oids=()
    shift 2
    while IFS= read -r entry; do
        want["${entry#*$TAB}"]=${entry%%$TAB*}
    done < <(git -C "$REPO" -c core.quotePath=false ls-tree -r "$commit" -- "$@")
    while IFS=' ' read -r -d '' kind perm path; do
        if [ "$kind" = l ]; then
            have["$path"]="120000 blob $(readlink -n -- "$dir/$path" | git -C "$REPO" hash-object --stdin)"
        else
            files+=("$path")
            if (( 8#$perm & 8#100 )); then have["$path"]=100755; else have["$path"]=100644; fi
        fi
    done < <(cd "$dir" && find . -mindepth 1 \( -type f -o -type l \) -printf '%y %m %P\0')
    if [ "${#files[@]}" -gt 0 ]; then
        mapfile -t oids < <(for path in "${files[@]}"; do printf '%s\n' "$dir/$path"; done \
            | git -C "$REPO" hash-object --no-filters --stdin-paths)
    fi
    for i in "${!files[@]}"; do
        have["${files[$i]}"]+=" blob ${oids[$i]:-}"
    done
    for path in "${!want[@]}" "${!have[@]}"; do
        [ "${want[$path]:-}" = "${have[$path]:-}" ] || printf '%s\n' "$path"
    done | LC_ALL=C sort -u
}

freeze() {
    local commit changed stamp frozen differ
    if ! commit=$(git -C "$REPO" rev-parse --verify --quiet 'HEAD^{commit}'); then
        echo "build.sh: found no commit to build in $REPO." >&2
        echo "  The image holds the files of one commit and is labeled with it, so build" >&2
        echo "  from a git checkout." >&2
        return 1
    fi
    if ! changed=$(git -C "$REPO" status --porcelain --untracked-files=all -- "${PACKAGED[@]}"); then
        echo "build.sh: git status failed in $REPO, so nothing shows what the build leaves out" >&2
        return 1
    fi
    if [ -n "$changed" ]; then
        echo "build.sh: the image holds only the files of commit $commit," >&2
        echo "  and these differ from it:" >&2
        printf '%s\n' "$changed" | sed 's/^/    /' >&2
        if [ "$UNCOMMITTED" = refuse ]; then
            echo "  Commit them, or build the commit without them with --ignore-uncommitted." >&2
            return 1
        fi
        echo "  --ignore-uncommitted was given, so the image leaves them out." >&2
    fi

    stamp=$(date -u +%Y-%m-%dT%H%M%SZ)
    frozen=$(mktemp -d "$HERE/.build-$stamp.XXXXXX") || return 1
    if ! mkdir "$frozen/.build-src" \
            || ! git -C "$REPO" archive --format=tar "$commit" | tar -x -C "$frozen/.build-src"; then
        echo "build.sh: could not freeze commit $commit into $frozen" >&2
        rm -rf "$frozen"
        return 1
    fi
    if ! differ=$(paths_unlike_commit "$commit" "$frozen/.build-src") || [ -n "$differ" ]; then
        echo "build.sh: git archive of commit $commit wrote files that are not the commit's:" >&2
        printf '%s\n' "$differ" | sed -n '1,10s/^/    /p' >&2
        echo "  An attribute changes what git archive writes: export-ignore, export-subst, text," >&2
        echo "  eol or filter, set in .gitattributes, .git/info/attributes or git's global or" >&2
        echo "  system attributes file. Remove it: the image must hold the commit it names." >&2
        rm -rf "$frozen"
        return 1
    fi
    if ! sed -e "s/@COMMIT@/$commit/" -e "s/@SOURCE_FILES@/committed/" \
            "$frozen/.build-src/container/sgpu.def" > "$frozen/sgpu.def" \
            || ! printf '%s\n' "$commit" > "$frozen/commit"; then
        echo "build.sh: could not freeze commit $commit into $frozen" >&2
        rm -rf "$frozen"
        return 1
    fi
    if ! grep -Eq "^[[:space:]]+Built_from_commit[[:space:]]+$commit\$" "$frozen/sgpu.def" \
            || ! grep -Eq '^[[:space:]]+Source_files[[:space:]]+committed$' "$frozen/sgpu.def"; then
        echo "build.sh: the definition in commit $commit does not label the image" >&2
        echo "  Built_from_commit $commit and Source_files committed; refusing to build" >&2
        echo "  an image that does not say what it holds" >&2
        rm -rf "$frozen"
        return 1
    fi
    echo "staged : $(find "$frozen/.build-src" -type f | wc -l) files of commit $commit" >&2
    echo "commit : $(git -C "$REPO" log --oneline -1 "$commit")" >&2
    echo "labels : Built_from_commit $commit, Source_files committed" >&2
    printf '%s\n' "$frozen"
}

thaw() {
    local frozen=$1 commit differ
    if ! read -r commit 2>/dev/null < "$frozen/commit" \
            || ! [[ $commit =~ ^[0-9a-f]{40}([0-9a-f]{24})?$ ]] \
            || ! git -C "$REPO" cat-file -e "$commit^{commit}" 2>/dev/null; then
        echo "build.sh: $frozen names no commit of $REPO in its commit file, so nothing" >&2
        echo "  shows what it holds, and nothing is built. Run build.sh again." >&2
        return 1
    fi
    if ! differ=$(paths_unlike_commit "$commit" "$frozen/.build-src") || [ -n "$differ" ]; then
        echo "build.sh: the files in $frozen/.build-src are not those of commit $commit," >&2
        echo "  which build.sh froze there:" >&2
        printf '%s\n' "$differ" | sed -n '1,10s/^/    /p' >&2
        echo "  Nothing is built. Run build.sh again." >&2
        return 1
    fi
    if ! sed -e "s/@COMMIT@/$commit/" -e "s/@SOURCE_FILES@/committed/" \
            "$frozen/.build-src/container/sgpu.def" | cmp -s - "$frozen/sgpu.def"; then
        echo "build.sh: $frozen/sgpu.def is not the definition of commit $commit with its" >&2
        echo "  labels, which build.sh froze there. Nothing is built. Run build.sh again." >&2
        return 1
    fi
    echo "commit : $(git -C "$REPO" log --oneline -1 "$commit")"
}

remove_frozen() {
    if rm -rf -- "$SGPU_FROZEN"; then
        echo "removed: $SGPU_FROZEN  (the frozen inputs of this build)"
    else
        echo "build.sh: could not remove the frozen inputs of this build, $SGPU_FROZEN;" >&2
        echo "  remove them by hand" >&2
    fi
}

if [ -z "${SGPU_FROZEN:-}" ]; then
    FROZEN=$(freeze) || exit 2
    if [ -z "${SLURM_JOB_ID:-}" ]; then
        LOGS="${SGPU_SLURM_LOGS:-$REPO/out/container}"
        mkdir -p "$LOGS" || exit 1
        PARTITION="${SGPU_BUILD_PARTITION:-${SGPU_SLURM_PARTITION:-}}"
        ACCOUNT="${SGPU_SLURM_ACCOUNT:-}"
        echo "frozen : $FROZEN"
        echo "queue  : ${PARTITION:-<default partition>}${ACCOUNT:+  account=$ACCOUNT}"
        echo "logs   : $LOGS/sgpu-sif-build-<jobid>.out"
        sbatch ${PARTITION:+--partition="$PARTITION"} ${ACCOUNT:+--account="$ACCOUNT"} \
            --job-name=sgpu-sif-build --time=01:00:00 --cpus-per-task=4 --mem=16G \
            --export="ALL,SGPU_FROZEN=$FROZEN" \
            --output="$LOGS/sgpu-sif-build-%j.out" "$HERE/build.sh"
        status=$?
        if [ "$status" -ne 0 ]; then
            echo "build.sh: sbatch exited $status, so the build may not be queued. Its frozen" >&2
            echo "  inputs stay at $FROZEN; remove them once squeue shows no" >&2
            echo "  sgpu-sif-build job that uses them." >&2
        fi
        exit "$status"
    fi
    SGPU_FROZEN="$FROZEN"
elif ! thaw "$SGPU_FROZEN"; then
    exit 2
fi

RUNTIME="${SGPU_CONTAINER_RUNTIME:-$(command -v apptainer)}"
if [ -z "$RUNTIME" ]; then
    echo "build.sh: found no apptainer on PATH" >&2
    echo "  load the module that provides it, or set SGPU_CONTAINER_RUNTIME" >&2
    remove_frozen
    exit 2
fi

CACHE="${APPTAINER_CACHEDIR:-${TMPDIR:-/tmp}/sgpu-sif-cache-$(id -un)}"
export APPTAINER_CACHEDIR="$CACHE"
mkdir -p "$APPTAINER_CACHEDIR" || exit 1
BUILD_TMP=$(mktemp -d "/tmp/sgpu-sif-${SLURM_JOB_ID:-$$}.XXXXXX") || exit 1
trap 'rm -rf "$BUILD_TMP"' EXIT
export APPTAINER_TMPDIR="$BUILD_TMP"
echo "runtime: $RUNTIME"
echo "cache  : $APPTAINER_CACHEDIR  ($(stat -f -c %T "$APPTAINER_CACHEDIR"))"
echo "tmp    : $APPTAINER_TMPDIR  ($(stat -f -c %T "$APPTAINER_TMPDIR"), $(df -h --output=avail "$APPTAINER_TMPDIR" | tail -1 | tr -d ' ') free)"
echo "frozen : $SGPU_FROZEN"
echo

cd "$SGPU_FROZEN" || exit 1

"$RUNTIME" build --fakeroot --force "$OUT" "$SGPU_FROZEN/sgpu.def"
status=$?
if [ "$status" -eq 0 ] && [ ! -f "$OUT" ]; then
    echo "build.sh: the runtime reported success, but there is no image at $OUT" >&2
    status=1
fi
echo
echo "ended  : $(date -Is)  status=$status"
remove_frozen
[ -f "$OUT" ] && ls -lh "$OUT" | awk '{print "image  : " $5 "  " $9}'
exit "$status"
