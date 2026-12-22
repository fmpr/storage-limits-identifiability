#!/bin/bash
# The estimator study of Section 5 (Table 4): ten-day windows starting on days 0, 8 and 16 of the 12-node sweep cells
# with four and six regions at kappa 0 and 3e-3, noise 0, 1% and 10%, eight starts, and the matched, piece-constrained
# and BLUE comparators. Reads results/sweep; writes results/estimator/grid/<cell>/fits.jsonl and report.md.
# Resumes after an interruption. About 60 hours on 12 cores.
# Usage: PROCS=12 bash scripts/run_estimator.sh
set -euo pipefail
source "$(dirname "$0")/common.sh"
G=$RES/estimator/grid
mkdir -p "$G"
cd "$ROOT/experiments"
$PY -u est_grade.py --anchors 0 8 16 --procs "${PROCS:-12}" --out "$G" > "$G/grade.log" 2>&1
log "$G" "estimator grid done"
$PY est_report.py "$G" > "$G/report.log" 2>&1
log "$G" "report written: $G/report.md"
