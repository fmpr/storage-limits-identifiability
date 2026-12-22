#!/bin/bash
# Plan revisions (Section 6) end to end: stage 1 (forks, surrogate A, adverse search, comparators B and B_region), one
# retry pass for failure records, plan freeze (refuses an incomplete stage 1), stage 2 (fits C), one retry pass, report.
# Reads results/estimator/grid; writes results/revisions. Status: results/revisions/status (one line per phase).
# Usage: PROCS=12 bash scripts/run_revisions.sh
set -u
source "$(dirname "$0")/common.sh"
OUT=${OUT:-$RES/revisions}
P=${PROCS:-12}
cd "$ROOT/experiments"
mkdir -p "$OUT"
st() { echo "$(date '+%F %T') $*" | tee -a "$OUT/status"; }

st "stage 1 start"
$PY rev_matched.py --procs "$P" --out "$OUT" || { st "stage 1 FAILED (exit $?)"; exit 1; }
$PY rev_matched.py --procs "$P" --out "$OUT" || { st "stage 1 retry FAILED (exit $?)"; exit 1; }  # retries failures only
st "stage 1 done"
$PY rev_est.py --plan --out "$OUT" > "$OUT/plan-summary.json" || { st "plan refused (stage 1 incomplete?)"; exit 1; }
st "plan frozen: $($PY -c "import json;print(json.load(open('$OUT/plan.json'))['plan_id'])")"
st "stage 2 start"
$PY rev_est.py --procs "$P" --out "$OUT" || { st "stage 2 FAILED (exit $?)"; exit 1; }
$PY rev_est.py --procs "$P" --out "$OUT" || { st "stage 2 retry FAILED (exit $?)"; exit 1; }
st "stage 2 done"
$PY rev_report.py --out "$OUT" > "$OUT/report.md" || { st "report FAILED (exit $?)"; exit 1; }
st "report written: $OUT/report.md"
