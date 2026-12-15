SGPU_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd) || return 1
export SGPU_ROOT
unset SGPU_DEPLOY_LOCK_FD
SGPU_LOCK_PROBE_SECONDS=${SGPU_LOCK_PROBE_SECONDS:-15}
if [[ ! $SGPU_LOCK_PROBE_SECONDS =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
    echo "env.sh: SGPU_LOCK_PROBE_SECONDS needs a nonnegative number of seconds, and nothing runs" >&2
    return 1
fi
export SGPU_LOCK_PROBE_SECONDS
if [ -e "$SGPU_ROOT/.deploy.lock" ] || [ -L "$SGPU_ROOT/.deploy.lock" ] \
        || [ -e "$SGPU_ROOT/DEPLOYED" ] || [ -L "$SGPU_ROOT/DEPLOYED" ]; then
    if [ ! -f "$SGPU_ROOT/.deploy.lock" ] || [ -L "$SGPU_ROOT/.deploy.lock" ] \
            || [ ! -r "$SGPU_ROOT/.deploy.lock" ] \
            || ! exec {SGPU_DEPLOY_LOCK_FD}<"$SGPU_ROOT/.deploy.lock"; then
        echo "env.sh: $SGPU_ROOT/.deploy.lock is not a regular file this account can read," >&2
        echo "  so nothing keeps a deploy from changing $SGPU_ROOT while sgpu runs, and" >&2
        echo "  nothing runs. Deploy again." >&2
        return 1
    fi
    if ! SGPU_LOCK_DEADLINE=$(awk -v probe="$SGPU_LOCK_PROBE_SECONDS" \
            'BEGIN { print probe == 0 ? 0 : 10 + probe }'); then
        return 1
    fi
    if [ "$SGPU_LOCK_DEADLINE" = 0 ]; then
        flock -s -w 10 -E 75 "$SGPU_DEPLOY_LOCK_FD"
    else
        timeout -s KILL "$SGPU_LOCK_DEADLINE" flock -s -w 10 -E 75 "$SGPU_DEPLOY_LOCK_FD"
    fi
    case $? in
        0) ;;
        124|137)
            echo "env.sh: the lock service of $SGPU_ROOT did not answer in $SGPU_LOCK_DEADLINE s, so nothing keeps a deploy apart from running scripts, and nothing runs" >&2
            exec {SGPU_DEPLOY_LOCK_FD}<&-
            unset SGPU_DEPLOY_LOCK_FD
            return 1 ;;
        75)
            echo "env.sh: a deploy into $SGPU_ROOT is under way: it holds .deploy.lock there," >&2
            echo "  so nothing runs. Run again once the deploy has finished." >&2
            return 1 ;;
        *)
            echo "env.sh: flock could not lock $SGPU_ROOT/.deploy.lock, so nothing keeps a" >&2
            echo "  deploy from changing $SGPU_ROOT while sgpu runs, and nothing runs." >&2
            return 1 ;;
    esac
fi
if [ -e "$SGPU_ROOT/DEPLOYING" ] || [ -L "$SGPU_ROOT/DEPLOYING" ]; then
    echo "env.sh: a deploy into $SGPU_ROOT started and did not finish ($SGPU_ROOT/DEPLOYING)," >&2
    echo "  so its scripts, configuration and image need not match DEPLOYED, and nothing runs." >&2
    echo "  Deploy again." >&2
    return 1
fi
if [ -z "${SGPU_CMD:-}" ] && { [ -e "$SGPU_ROOT/DEPLOYED" ] || [ -L "$SGPU_ROOT/DEPLOYED" ]; }; then
    if [ -L "$SGPU_ROOT/DEPLOYED" ] || [ ! -f "$SGPU_ROOT/DEPLOYED" ]; then
        echo "env.sh: $SGPU_ROOT/DEPLOYED is not a regular file, so nothing shows which" >&2
        echo "  image this deployment runs, and nothing runs. Deploy again, or set SGPU_CMD." >&2
        return 1
    fi
    SGPU_CMD="$SGPU_ROOT/container/sgpu-container"
fi
if [ -z "${SGPU_CMD:-}" ]; then
    for _cmd in "$SGPU_ROOT/.venv/bin/sgpu" "$SGPU_ROOT/container/sgpu-container"; do
        [ -x "$_cmd" ] && { SGPU_CMD="$_cmd"; break; }
    done
    unset _cmd
fi
export SGPU_CMD="${SGPU_CMD:-$SGPU_ROOT/.venv/bin/sgpu}"

unset PYTHONPATH

STORE=("$SGPU_CMD" store)

export STOPPED_EARLY=75

if [ -z "${SGPU_PYTHON:-}" ] && [ ! -x "$SGPU_ROOT/.venv/bin/python" ]; then
    SGPU_PYTHON=$(command -v python3 2>/dev/null)
fi
export SGPU_PYTHON="${SGPU_PYTHON:-$SGPU_ROOT/.venv/bin/python}"

export FS_PROBE_PATHS="${FS_PROBE_PATHS:-}"
export PROBE_TIMEOUT="${PROBE_TIMEOUT:-20}"
export FSLATENCY_CSV="${FSLATENCY_CSV:-$SGPU_ROOT/out/fslatency/latency.csv}"

for _cfg in "$SGPU_ROOT/configfiles/store.toml" "$SGPU_ROOT/store.toml"; do
    if [ -f "$_cfg" ]; then
        export SGPU_STORE_CONFIG="${SGPU_STORE_CONFIG:-$_cfg}"
        break
    fi
done
for _cfg in "$SGPU_ROOT/configfiles/sweep.toml" "$SGPU_ROOT/sweep.toml"; do
    if [ -f "$_cfg" ]; then
        export SGPU_SWEEP_CONFIG="${SGPU_SWEEP_CONFIG:-$_cfg}"
        break
    fi
done
for _cfg in "$SGPU_ROOT/configfiles/scope.local.toml" "$SGPU_ROOT/configfiles/scope.toml" \
            "$SGPU_ROOT/scope.local.toml" "$SGPU_ROOT/scope.toml"; do
    if [ -e "$_cfg" ]; then
        export SGPU_SCOPE_CONFIG="${SGPU_SCOPE_CONFIG:-$_cfg}"
        break
    fi
done
unset _cfg

if [ "${RESOLVE_STORE_PATHS:-1}" != 0 ]; then
    _parts=${SGPU_STORE_PARTS:-$("${STORE[@]}" config path parts)} &&
        _backfill=${BACKFILL_DIR:-$("${STORE[@]}" config path backfill)} || {
        echo "env.sh: sgpu could not resolve the store paths (above), so nothing runs." >&2
        unset _parts _backfill
        return 1
    }
    export SGPU_STORE_PARTS="$_parts"
    export BACKFILL_DIR="${_backfill:-$SGPU_ROOT/out/store_backfill}"
    unset _parts _backfill
fi
