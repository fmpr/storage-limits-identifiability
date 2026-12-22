#!/bin/bash
# Start strategies for the estimator (Supplement E.1-E.2). Usage: bash scripts/run_start_strategies.sh pilot|full [PROCS] [OUT]
#   pilot: stage 0 (287 windows, no fits), plan freeze (refuses a changed plan), the pilot tasks, one retry pass,
#          report. The full ETA is restated from the pilot before "full" is launched.
#   full:  stage 0 and the plan freeze if OUT has no plan yet, then every task of the frozen plan (records of the same
#          build and plan are reused), one retry pass, report.
# Reads results/estimator/grid. OUT defaults to results/start-div (the paper's full run is results/start-div-full).
# Status: $OUT/status (one line per phase). The truth-start controls: python experiments/start_div_econtrols.py
set -u
MODE=${1:?pilot or full}
PROCS=${2:-32}
source "$(dirname "$0")/common.sh"
OUT=${3:-$RES/start-div}
cd "$ROOT/experiments"
mkdir -p "$OUT"
st() { echo "$(date '+%F %T') $*" | tee -a "$OUT/status"; }

st "$MODE start on $(hostname), $PROCS processes"
if [ "$MODE" = pilot ] || [ ! -f "$OUT/plan.json" ]; then
  $PY -u start_div.py --stage0 --procs "$PROCS" --out "$OUT" || { st "stage 0 FAILED (exit $?)"; exit 1; }
  $PY -u start_div.py --stage0 --procs "$PROCS" --out "$OUT" || { st "stage 0 retry FAILED (exit $?)"; exit 1; }
  st "stage 0 done"
  $PY -u start_div.py --plan --out "$OUT" > "$OUT/plan-summary.json" || { st "plan refused"; exit 1; }
  st "plan frozen: $($PY -c "import json;print(json.load(open('$OUT/plan.json'))['plan_id'])")"
fi
FLAG=
[ "$MODE" = pilot ] && FLAG=--pilot
$PY -u start_div.py $FLAG --procs "$PROCS" --out "$OUT" || { st "$MODE FAILED (exit $?)"; exit 1; }
$PY -u start_div.py $FLAG --procs "$PROCS" --out "$OUT" || { st "$MODE retry FAILED (exit $?)"; exit 1; }
st "$MODE tasks done"
$PY start_div_report.py --out "$OUT" > "$OUT/report-$MODE.md" || { st "report FAILED (exit $?)"; exit 1; }
st "report written: $OUT/report-$MODE.md"
