#!/bin/bash
# Mixed-integer search for better estimator points (Supplement D): 48 windows of the estimator grid, SOS1 formulation,
# 300 s per window. Needs Gurobi (gurobipy and a licence). Reads results/estimator/grid; writes results/estimator/better-point.
# Usage: PROCS=3 bash scripts/run_better_point.sh
set -euo pipefail
source "$(dirname "$0")/common.sh"
B=$RES/estimator/better-point
mkdir -p "$B"
cd "$ROOT/experiments"
$PY -u est_miqp.py --grid "$RES/estimator/grid" --procs "${PROCS:-3}" --time 300 --out "$B/bps.jsonl" > "$B/run.log" 2>&1
log "$B" "search done"
$PY est_miqp.py --report "$B/bps.jsonl" > "$B/report.log" 2>&1
log "$B" "report written"
