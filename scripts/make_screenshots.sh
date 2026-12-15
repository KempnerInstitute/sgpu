#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
  cat <<'USAGE'
Usage: scripts/make_screenshots.sh

Regenerate the documentation's terminal captures from live data: the figures
scope-timeseries.svg, scope-efficiency.svg and view-outline.svg in docs/figures, and
the text captures onejob.txt and summary.txt in docs/scope. Run it where sgpu can
measure jobs. User, account, QOS and partition names are replaced with pseudonyms
before anything is written. The names are those each capture shows for its jobs: the
User, Account and Partition lines, the USER, ACCOUNT, QOS and PARTITION columns, the
outline's user lines. The time-series figure shows no user or account and is not
masked. When a capture shows no user or account name, shows names that cannot be told
apart from the rest of its text (job names from --show name, --per-gpu or --per-node,
or the GROUP column of --group), or any step fails, the run stops and the existing
captures stay as they were; they are replaced only once every new one is complete and
masked.

Required:
  TS_JOB          a GPU job id for the time-series figure. Pick a busy job: a flat
                  line at 0% shows nothing.
  SUM_SELECT      the sgpu scope finished selection for the partition summary (text
                  captures), for example "-p <gpu-partition> -D 1".

Optional:
  TS_NODE         node name, needed only when TS_JOB spans several nodes.
  TS_GPUS         GPU ids to plot. Each card is one panel, so two are enough.
  ONE_JOB         the job for the one-job text capture (default TS_JOB). A middling
                  job suits the table; the chart needs a busy one.
  SUM_USER        a user with a spread of efficiencies, so a wasteful job appears
                  beside a busy one.
  EFF_SELECT      the selection for the efficiency figure (default "-N 15").
  VIEW_SELECT     the selection for the view outline (default "-j TS_JOB"). Prefer a
                  few named jobs: a partition-wide outline is thousands of pixels tall.
  MASK_ACCOUNT    account name shown in the one-job capture (default lab_alice).
  MASK_PARTITION  partition name shown in the one-job capture (default gpu).
  ONLY            svg or text, to refresh only the figures or only the text captures
                  (default all). ONLY=svg leaves docs/scope untouched.
  SGPU            the sgpu command (default sgpu).
  PYBIN           a Python with rich installed, for ansi2svg.py (default python3).
USAGE
}

case "${1:-}" in
  -h|--help) usage; exit 0 ;;
esac

cd "$ROOT"

SGPU="${SGPU:-sgpu}"
PYBIN="${PYBIN:-python3}"
ansi2svg() { "$PYBIN" "$ROOT/scripts/ansi2svg.py" "$1" "$2"; }

export FORCE_COLOR=1
TS_JOB="${TS_JOB:?set TS_JOB to a GPU job id for the time-series screenshot}"
TS_NODE_ARGS=()
[ -n "${TS_NODE:-}" ] && TS_NODE_ARGS=(--nodename "$TS_NODE")
TS_GPU_ARGS=()
[ -n "${TS_GPUS:-}" ] && TS_GPU_ARGS=(--gpuid "$TS_GPUS")
ONE_JOB="${ONE_JOB:-$TS_JOB}"
EFF_SELECT="${EFF_SELECT:--N 15}"
SUM_USER_ARGS=()
[ -n "${SUM_USER:-}" ] && SUM_USER_ARGS=(-u "$SUM_USER")
ONLY="${ONLY:-all}"
want() { [ "$ONLY" = all ] || [ "$ONLY" = "$1" ]; }
VIEW_SELECT="${VIEW_SELECT:--j $TS_JOB}"
MASK_ACCOUNT="${MASK_ACCOUNT:-lab_alice}"
MASK_PARTITION="${MASK_PARTITION:-gpu}"

if want text; then
  SUM_SELECT="${SUM_SELECT:?set SUM_SELECT to the summary selection, for example: -p <gpu-partition> -D 1}"
fi

mkdir -p docs/figures docs/scope
STAGE="$(mktemp -d docs/.captures.XXXXXX)"
trap 'rm -rf "$STAGE"' EXIT

masked() { "$PYBIN" "$ROOT/scripts/mask_users.py" --names-in "$1"; }
masked_title() { printf '%s' "$2" | masked "$1"; }
mask_scope() {
  sed -e "s/^\(  Account:   \).*\$/\1$MASK_ACCOUNT/" \
      -e "s/^\(  Partition: \).*\$/\1$MASK_PARTITION/"
}
mask_endpoint() { sed -E 's#(https?://)[^ ]*@?[A-Za-z0-9._-]*(grafana\.net|prometheus[A-Za-z0-9._-]*)#\1***@prometheus.example.net#g'; }
text() { sed -e 's/[[:space:]]*$//' > "$1"; }
publish() { mv -f "$STAGE/${1##*/}" "$1"; echo "  updated $1"; }

if want svg; then
echo "[1/5] scope time series  (job $TS_JOB)"
TS_CMD=(scope -j "$TS_JOB" "${TS_NODE_ARGS[@]}" "${TS_GPU_ARGS[@]}" --plot-ts-overlay)
"$SGPU" "${TS_CMD[@]}" > "$STAGE/timeseries.raw"
ansi2svg "$STAGE/scope-timeseries.svg" "sgpu ${TS_CMD[*]}" < "$STAGE/timeseries.raw"

echo "[2/5] scope average efficiency  ($EFF_SELECT)"
NO_COLOR= FORCE_COLOR=1 "$SGPU" scope finished $EFF_SELECT > "$STAGE/efficiency.raw"
title="$(masked_title "$STAGE/efficiency.raw" "sgpu scope finished $EFF_SELECT")"
awk '/^[0-9]+\. Average efficiency/ {inside = 1; print; next}
     inside && /^[^ -]/ {exit}
     inside {print}' "$STAGE/efficiency.raw" \
  | sed -e :a -e '/^[[:space:]]*$/{$d;N;ba' -e '}' \
  | masked "$STAGE/efficiency.raw" \
  | ansi2svg "$STAGE/scope-efficiency.svg" "$title"
fi

if want text; then
echo "[3/5] scope one job  (job $ONE_JOB, owner masked)"
NO_COLOR=1 "$SGPU" scope -j "$ONE_JOB" > "$STAGE/onejob.raw"
masked "$STAGE/onejob.raw" < "$STAGE/onejob.raw" \
  | mask_scope \
  | text "$STAGE/onejob.txt"

echo "[4/5] scope partition summary  ($SUM_SELECT)"
NO_COLOR=1 "$SGPU" scope finished $SUM_SELECT "${SUM_USER_ARGS[@]}" > "$STAGE/summary.raw"
masked "$STAGE/summary.raw" < "$STAGE/summary.raw" \
  | "$PYBIN" "$ROOT/scripts/trim_rows.py" --column 8 --keep 6 \
  | text "$STAGE/summary.txt"
fi

if want svg; then
echo "[5/5] view outline  ($VIEW_SELECT)"
"$SGPU" view --outline $VIEW_SELECT > "$STAGE/outline.raw" 2>&1
title="$(masked_title "$STAGE/outline.raw" "sgpu view --outline $VIEW_SELECT")"
masked "$STAGE/outline.raw" < "$STAGE/outline.raw" \
  | mask_endpoint \
  | ansi2svg "$STAGE/view-outline.svg" "$title"
fi

if want svg; then
  publish docs/figures/scope-timeseries.svg
  publish docs/figures/scope-efficiency.svg
  publish docs/figures/view-outline.svg
fi
if want text; then
  publish docs/scope/onejob.txt
  publish docs/scope/summary.txt
fi

echo "done."
