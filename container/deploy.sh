#!/bin/bash
set -uo pipefail

SGPU_LOCK_PROBE_SECONDS=${SGPU_LOCK_PROBE_SECONDS:-15}
if [[ ! $SGPU_LOCK_PROBE_SECONDS =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
    echo "deploy.sh: SGPU_LOCK_PROBE_SECONDS needs a nonnegative number of seconds, and nothing was deployed" >&2
    exit 1
fi
export SGPU_LOCK_PROBE_SECONDS

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO=$(dirname "$HERE")
for name in $(compgen -e GIT_); do
    [[ $name == GIT_CONFIG* ]] || unset "$name"
done
GIT_CEILING_DIRECTORIES=$(dirname "$REPO")
export GIT_CEILING_DIRECTORIES
PACKAGED=(src pyproject.toml setup.py setup.cfg MANIFEST.in README.md LICENSE container/sgpu.def)
CONTAINER=(sgpu-container sgpu.def build.sh README.md)
SHIPPED=(bin "${CONTAINER[@]/#/container/}")
NL=$'\n'
TAB=$'\t'

usage() {
    cat <<'USAGE'
Usage: deploy.sh [--dry-run] [--force] [--ignore-uncommitted] [--wait SECONDS] DEST

Copy the parts a scheduled round needs into a deployment directory, and nothing else.

  ./container/deploy.sh /path/to/deployment
  ./container/deploy.sh --dry-run /path/to/deployment    say what would move, move nothing
  ./container/deploy.sh --force /path/to/deployment      deploy an unverified image

A deployment is bin/, configfiles/ and container/: the shell scripts, the site's
TOML, the wrapper and the image. Not src/, because the Python is inside the image,
and not .venv/, tests/, out/ or .git/. bin/ and the tracked files of container/ are
the files of the checkout's HEAD commit, taken with git archive, so no untracked or
modified file reaches a deployment. It compares every file git archive wrote with the
commit, content and mode, and refuses on any difference, which an export-ignore,
export-subst, text, eol or filter attribute can cause. configfiles/ is the site's
configuration, which is not committed, and it is copied as it is in the tree. These
files are compared by content, never by size and time, so a changed file is always
copied. The image is container/sgpu.sif, or the file it links to. It is copied whole
to a new file in DEST/container, which must have the image's SHA-256 and, when the
image's labels could be read, show the same labels; only then is it renamed to
container/sgpu.sif. Otherwise the deploy deploys nothing and exits 1.
Nothing is edited on the way out. In a tree that holds DEPLOYED, bin/*/env.sh runs
container/sgpu-container unless SGPU_CMD names another command, so the deployed copy
is byte-identical to the committed one and runs the image this deploy checked.

It refuses when bin/, the tracked files of container/ or a file the image is built
from has uncommitted changes or is not tracked, and lists them. With
--ignore-uncommitted it deploys the commit without them, says so and records them in
DEPLOYED; --force does not skip this check. It refuses an image that is out of date,
even with --force: one whose Built_from_commit label names a commit in which a file
the image is built from differs from the commit it deploys. Those files are src/,
pyproject.toml, setup.py, setup.cfg, MANIFEST.in, README.md, LICENSE and
container/sgpu.def. Unless --force is given, it also refuses when DEST holds a .venv,
and when nothing shows that the image holds the Python of the commit it deploys: no
apptainer to inspect it with, an inspect that fails, no
Built_from_commit label, a label that ends in -dirty or names no commit here, or no
Source_files: committed label, which build.sh writes when the image holds the files of
that commit and nothing else. --force skips these checks, and a .venv it keeps is
still not used. It writes DEPLOYED with the full id of the commit whose files
it deployed, the Built_from_commit label read from the deployed copy of the image,
that copy's SHA-256, the file it was copied from, whether its provenance was
verified, the uncommitted files it left out, and who deployed it from where, and
removes access for other users from the deployment on every run.
DEPLOYED is written beside its final place and renamed over it, and the deploy
exits 1 when that fails. A DEST whose DEPLOYED is not a regular file, such as a
directory or a symbolic link, is refused, even with --force.
Before it changes anything in DEST, the deploy writes DEST/DEPLOYING, and it removes
that file only after DEPLOYED is written. While DEPLOYING exists, bin/*/env.sh runs
nothing, even with SGPU_CMD set, and container/sgpu-container exits 1 before it starts
anything, so a deploy that fails part way leaves scripts that refuse to run, never new
files under an old record. Deploy again to clear it.
Before that, the deploy takes a lock on DEST/.deploy.lock with flock (util-linux) and
holds it until it exits. A deploy that finds the lock taken by another deploy into the
same DEST says so, changes nothing and exits 2. bin/*/env.sh and
container/sgpu-container hold a shared lock on the same file for as long as they run,
so the deploy waits for them to finish, at most 60 seconds or the SECONDS --wait gives
(0 does not wait); when they still run after that, it changes nothing and exits 2. The
lock file stays in DEST.
USAGE
}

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

label() {
    printf '%s\n' "$1" | sed -n "/^$2: /{s///p;q;}"
}

DRY=0
FORCE=0
UNCOMMITTED=refuse
WAIT=60
DEST=""
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY=1 ;;
        --force)   FORCE=1 ;;
        --ignore-uncommitted) UNCOMMITTED=ignore ;;
        --wait)
            case "${2:-}" in
                ""|*[!0-9]*)
                    echo "deploy.sh: --wait needs a whole number of seconds after it" >&2
                    exit 2 ;;
            esac
            WAIT=$((10#$2))
            shift ;;
        -h|--help) usage; exit 0 ;;
        -*)        echo "deploy.sh: unknown option $1" >&2; exit 2 ;;
        *)         DEST="$1" ;;
    esac
    shift
done
[ -n "$DEST" ] || { echo "deploy.sh: give a destination directory" >&2; exit 2; }

SIF="$HERE/sgpu.sif"
[ -f "$SIF" ] || { echo "deploy.sh: no image at $SIF; run container/build.sh" >&2; exit 2; }

if ! COMMIT=$(git -C "$REPO" rev-parse --verify --quiet 'HEAD^{commit}'); then
    echo "deploy.sh: found no commit to deploy in $REPO." >&2
    echo "  A deployment holds the files of one commit and names it, so deploy from a git" >&2
    echo "  checkout." >&2
    exit 2
fi
if ! CHANGED=$(git -C "$REPO" status --porcelain --untracked-files=all -- "${SHIPPED[@]}" "${PACKAGED[@]}"); then
    echo "deploy.sh: git status failed in $REPO, so nothing shows what the deploy leaves out" >&2
    exit 2
fi
LEFT_OUT="none"
if [ -n "$CHANGED" ]; then
    echo "deploy.sh: this deploy holds only what commit $COMMIT holds," >&2
    echo "  and these differ from it:" >&2
    printf '%s\n' "$CHANGED" | sed 's/^/    /' >&2
    if [ "$UNCOMMITTED" = refuse ]; then
        echo "  Commit them, or deploy the commit without them with --ignore-uncommitted." >&2
        exit 2
    fi
    echo "  --ignore-uncommitted was given, so the deployment leaves them out." >&2
    LEFT_OUT=$(printf '%s\n' "$CHANGED" | sed 's/^...//')
    LEFT_OUT="left out (--ignore-uncommitted): ${LEFT_OUT//$NL/, }"
fi

RUNTIME="${SGPU_CONTAINER_RUNTIME:-$(command -v apptainer)}"
LABEL=""
SOURCES=""
INSPECTED_SOURCE=0
UNVERIFIED=""
STALE=""
REMEDY="Rebuild from a clean tree with ./container/build.sh"
if [ -z "$RUNTIME" ]; then
    UNVERIFIED="found no apptainer on PATH to read the image's labels with"
    REMEDY="Load the module that provides it, or set SGPU_CONTAINER_RUNTIME"
elif ! INSPECTED=$("$RUNTIME" inspect "$SIF" 2>&1); then
    UNVERIFIED="$RUNTIME inspect could not read the image's labels"
    printf '%s\n' "$INSPECTED" | sed 's/^/  /' >&2
else
    INSPECTED_SOURCE=1
    LABEL=$(label "$INSPECTED" Built_from_commit)
    SOURCES=$(label "$INSPECTED" Source_files)
    BUILT_FROM=${LABEL%-dirty}
    if [ -z "$LABEL" ]; then
        UNVERIFIED="the image has no Built_from_commit label"
    elif ! git -C "$REPO" rev-parse --quiet --verify "$BUILT_FROM^{commit}" >/dev/null 2>&1; then
        UNVERIFIED="the image names $LABEL, which is not a commit here"
    elif ! INPUTS=$(git -C "$REPO" diff --name-only "$BUILT_FROM" "$COMMIT" -- "${PACKAGED[@]}"); then
        UNVERIFIED="git could not compare $BUILT_FROM (the image) with $COMMIT (this deploy)"
    elif [ -n "$INPUTS" ]; then
        STALE="${INPUTS//$NL/, }"
    elif [ "$LABEL" != "$BUILT_FROM" ]; then
        UNVERIFIED="the image was built from a tree with uncommitted changes ($LABEL)"
    elif [ "$SOURCES" != committed ]; then
        UNVERIFIED="the image has no Source_files: committed label, so it may hold files outside $LABEL"
    fi
fi
if [ -n "$STALE" ]; then
    echo "deploy.sh: the image is out of date. These files it is built from differ between" >&2
    echo "  commit $BUILT_FROM, which built it, and commit $COMMIT," >&2
    echo "  which this deploy holds: $STALE." >&2
    echo "  Rebuild with ./container/build.sh, then deploy. --force does not skip this check." >&2
    exit 2
fi
if [ -n "$UNVERIFIED" ]; then
    echo "deploy.sh: $UNVERIFIED," >&2
    echo "  so nothing shows that the image holds the Python of this tree." >&2
    if [ "$FORCE" = 0 ]; then
        echo "  $REMEDY; or deploy unchecked with --force." >&2
        exit 2
    fi
    echo "deploy.sh: --force was given, so this deploy skips the image provenance check;" >&2
    echo "  DEPLOYED records the image as unverified." >&2
fi

if [ -e "$DEST/.venv" ] || [ -L "$DEST/.venv" ]; then
    echo "deploy.sh: $DEST/.venv exists, and an sgpu there need not hold the Python" >&2
    echo "  of the image this deploy checks." >&2
    if [ "$FORCE" = 0 ]; then
        echo "  Remove it, or deploy anyway with --force." >&2
        exit 2
    fi
    echo "deploy.sh: --force was given, so $DEST/.venv stays. The deployed scripts do not" >&2
    echo "  use it: they run container/sgpu-container unless SGPU_CMD names another command." >&2
fi

RECORD="$DEST/DEPLOYED"
if [ -L "$RECORD" ] || { [ -e "$RECORD" ] && [ ! -f "$RECORD" ]; }; then
    echo "deploy.sh: $RECORD is not a regular file, so this deploy cannot record" >&2
    echo "  what it deploys there. Remove it, then deploy again." >&2
    exit 2
fi

TREE=""
STAGED=""
IMAGE_STAGED=""
MARKER="$DEST/DEPLOYING"
MARKED=0
cleanup() {
    rm -rf ${TREE:+"$TREE"} ${STAGED:+"$STAGED"} ${IMAGE_STAGED:+"$IMAGE_STAGED"}
    if [ "$MARKED" = 1 ]; then
        echo "deploy.sh: the deploy did not finish, so $MARKER stays and the scripts in" >&2
        echo "  $DEST refuse to run. Fix the cause above, then deploy again." >&2
    fi
}
trap cleanup EXIT
FILES=(bin)
for f in "${CONTAINER[@]}"; do
    git -C "$REPO" cat-file -e "$COMMIT:container/$f" 2>/dev/null && FILES+=("container/$f")
done
if ! TREE=$(mktemp -d "${TMPDIR:-/tmp}/sgpu-deploy.XXXXXX") \
        || ! git -C "$REPO" archive --format=tar "$COMMIT" -- "${FILES[@]}" | tar -x -C "$TREE"; then
    echo "deploy.sh: could not take bin/ and container/ from commit $COMMIT" >&2
    exit 1
fi
if ! DIFFER=$(paths_unlike_commit "$COMMIT" "$TREE" "${FILES[@]}") || [ -n "$DIFFER" ]; then
    echo "deploy.sh: git archive of commit $COMMIT wrote files that are not the commit's:" >&2
    printf '%s\n' "$DIFFER" | sed -n '1,10s/^/    /p' >&2
    echo "  An attribute changes what git archive writes: export-ignore, export-subst, text," >&2
    echo "  eol or filter, set in .gitattributes, .git/info/attributes or git's global or" >&2
    echo "  system attributes file. Remove it: a deployment must hold the commit it names." >&2
    exit 2
fi

deploy_flock() {
    local wait=$1 deadline status
    shift
    deadline=$(awk -v wait="$wait" -v probe="$SGPU_LOCK_PROBE_SECONDS" \
        'BEGIN { print probe == 0 ? 0 : wait + probe }') || return 1
    if [ "$deadline" = 0 ]; then
        flock "$@"
    else
        timeout -s KILL "$deadline" flock "$@"
    fi
    status=$?
    if [ "$status" = 124 ] || [ "$status" = 137 ]; then
        echo "deploy.sh: the lock service of $DEST did not answer in $deadline s, so nothing keeps a deploy apart from running scripts, and nothing was deployed" >&2
        exec 9<&-
    fi
    return "$status"
}

lock_dest() {
    local lock="$DEST/.deploy.lock" status
    if [ -L "$lock" ] || { [ -e "$lock" ] && [ ! -f "$lock" ]; }; then
        echo "deploy.sh: $lock is not a regular file, so this deploy cannot keep other" >&2
        echo "  deploys out of $DEST, and nothing is deployed. Remove it, then deploy again." >&2
        return 2
    fi
    if ! mkdir -p "$DEST" || ! exec 9<>"$lock"; then
        echo "deploy.sh: could not open $lock, which keeps deploys and sgpu commands in" >&2
        echo "  $DEST apart, so nothing is deployed" >&2
        return 1
    fi
    deploy_flock 0 -n -s -E 75 9
    status=$?
    if [ "$status" = 124 ] || [ "$status" = 137 ]; then
        return 1
    elif [ "$status" = 75 ]; then
        echo "deploy.sh: another deploy into $DEST is under way (it holds $lock)," >&2
        echo "  so this one changes nothing. Let it finish, then deploy again." >&2
        return 2
    elif [ "$status" != 0 ]; then
        echo "deploy.sh: flock could not lock $lock, so nothing keeps another deploy out of" >&2
        echo "  $DEST, and nothing is deployed" >&2
        return 1
    fi
    deploy_flock 0 -n -x -E 75 9
    status=$?
    if [ "$status" = 75 ]; then
        echo "deploy.sh: sgpu commands started from $DEST are running (they hold $lock);" >&2
        echo "  waiting up to ${WAIT}s for them to finish" >&2
        deploy_flock "$WAIT" -x -w "$WAIT" -E 75 9
        status=$?
    fi
    if [ "$status" = 124 ] || [ "$status" = 137 ]; then
        return 1
    elif [ "$status" = 75 ]; then
        echo "deploy.sh: $lock is still held after ${WAIT}s, by sgpu commands started from" >&2
        echo "  $DEST or by another deploy, so this one changes nothing. Let them finish, or" >&2
        echo "  stop them as container/README.md says, then deploy again." >&2
        return 2
    elif [ "$status" != 0 ]; then
        echo "deploy.sh: flock could not lock $lock, so nothing keeps sgpu commands and" >&2
        echo "  other deploys out of $DEST, and nothing is deployed" >&2
        return 1
    fi
}

mark_deploying() {
    if ! mkdir -p "$DEST" || ! STAGED=$(mktemp -d "$DEST/.DEPLOYED.XXXXXX") \
            || ! printf '%-12s %s\n' commit "$COMMIT" started_at "$(date -Is)" \
                started_by "$(id -un)@$(hostname -s)" > "$STAGED/DEPLOYING" \
            || ! chmod o-rwx "$STAGED/DEPLOYING" || ! mv -T "$STAGED/DEPLOYING" "$MARKER"; then
        echo "deploy.sh: could not write $MARKER, which keeps the scripts in $DEST from" >&2
        echo "  running while the deploy changes them, so nothing is deployed" >&2
        return 1
    fi
    MARKED=1
}

stage_image() {
    local want staged_label staged_sources
    IMAGE_FROM=$(readlink -f -- "$SIF")
    if ! IMAGE_STAGED=$(mktemp "$DEST/container/.sgpu.sif.XXXXXX") \
            || ! cp -L --preserve=mode,timestamps -- "$SIF" "$IMAGE_STAGED" \
            || ! chmod o-rwx "$IMAGE_STAGED" \
            || ! want=$(sha256sum < "$SIF") || ! IMAGE_SUM=$(sha256sum < "$IMAGE_STAGED"); then
        echo "deploy.sh: could not copy $SIF into $DEST/container, so nothing is deployed" >&2
        return 1
    fi
    if [ "$IMAGE_SUM" != "$want" ]; then
        echo "deploy.sh: the copy of $SIF in $DEST/container is not byte for byte the image," >&2
        echo "  so nothing is deployed. Deploy again." >&2
        return 1
    fi
    IMAGE_SUM=${IMAGE_SUM%% *}
    [ "$INSPECTED_SOURCE" = 1 ] || return 0
    if ! INSPECTED=$("$RUNTIME" inspect "$IMAGE_STAGED" 2>&1); then
        echo "deploy.sh: $RUNTIME inspect could not read the labels of the copy of the image in" >&2
        echo "  $DEST/container, so nothing is deployed:" >&2
        printf '%s\n' "$INSPECTED" | sed 's/^/  /' >&2
        return 1
    fi
    staged_label=$(label "$INSPECTED" Built_from_commit)
    staged_sources=$(label "$INSPECTED" Source_files)
    if [ "$staged_label" != "$LABEL" ] || [ "$staged_sources" != "$SOURCES" ]; then
        echo "deploy.sh: the copy of the image in $DEST/container shows Built_from_commit" >&2
        echo "  ${staged_label:-<none>} and Source_files ${staged_sources:-<none>}, not the" >&2
        echo "  ${LABEL:-<none>} and ${SOURCES:-<none>} this deploy checked, so nothing is deployed." >&2
        return 1
    fi
    LABEL=$staged_label
}

RSYNC=(rsync -a --checksum)
[ "$DRY" = 1 ] && RSYNC+=(--dry-run --itemize-changes)

echo "from   : $REPO  (commit $COMMIT)"
echo "image  : $(basename "$SIF")  (Built_from_commit ${LABEL:-<unlabeled>})"
echo "to     : $DEST"
echo

if [ "$DRY" = 0 ]; then
    lock_dest || exit $?
    mark_deploying || exit 1
    mkdir -p "$DEST/container" || exit 1
    stage_image || exit 1
fi

"${RSYNC[@]}" --delete "$TREE/bin/" "$DEST/bin/" || exit 1
"${RSYNC[@]}" --delete "$REPO/configfiles/" "$DEST/configfiles/" || exit 1
for f in "${CONTAINER[@]}"; do
    [ -e "$TREE/container/$f" ] && { "${RSYNC[@]}" "$TREE/container/$f" "$DEST/container/" || exit 1; }
done

has_health_gate() {
    local dir=$1 table=$'(^|\n)[ \t]*(\\[health\\]|\\[health\\.|\\[\\[health\\.)'
    [ -e "$dir/sweep-health-gate.toml" ] && return 0
    [ -r "$dir/sweep.toml" ] || return 1
    [[ $(< "$dir/sweep.toml") =~ $table ]]
}
checked_configfiles=$DEST/configfiles
[ "$DRY" = 1 ] && checked_configfiles=$REPO/configfiles
if ! has_health_gate "$checked_configfiles"; then
    echo "deploy.sh: $DEST has no health gate configuration: storage and the status page will not be checked" >&2
fi

if [ "$DRY" = 1 ]; then
    "${RSYNC[@]}" --copy-links "$SIF" "$DEST/container/" || exit 1
    echo
    echo "(dry run: nothing written)"
    exit 0
fi

if ! mv -T -- "$IMAGE_STAGED" "$DEST/container/sgpu.sif"; then
    echo "deploy.sh: could not put the image in place at $DEST/container/sgpu.sif" >&2
    exit 1
fi

chmod -R o-rwx "$DEST" || exit 1

PROVENANCE="verified"
[ -n "$UNVERIFIED" ] && PROVENANCE="unverified (--force): $UNVERIFIED"
record() {
    printf '%-12s %s\n' commit "$COMMIT" image_label "${LABEL:-<unlabeled>}" \
        image_sha256 "$IMAGE_SUM" image_from "$IMAGE_FROM" \
        provenance "$PROVENANCE" uncommitted "$LEFT_OUT" deployed_at "$(date -Is)" \
        deployed_by "$(id -un)@$(hostname -s)" from "$REPO"
}
if ! record > "$STAGED/DEPLOYED" || ! chmod o-rwx "$STAGED/DEPLOYED" \
        || ! mv -T "$STAGED/DEPLOYED" "$RECORD"; then
    echo "deploy.sh: could not write $RECORD, so it does not record the commit and the" >&2
    echo "  image this deployment now holds." >&2
    exit 1
fi
rm -f -- "$MARKER" || exit 1
MARKED=0

echo
echo "deployed:"
sed 's/^/  /' "$RECORD"
echo
echo "check it answers the way the checkout does:"
q="'" e="'\\''"
echo "  ( cd '${DEST//$q/$e}' && . bin/sweep/env.sh && \"\${SWEEP[@]}\" config )"
