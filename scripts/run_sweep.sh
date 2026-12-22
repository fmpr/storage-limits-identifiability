#!/bin/bash
# The sweep of Section 4: closed-loop episodes in every cell (8 networks, 3 plan types, tracking and bands modes,
# 30 days, H = 3), exact strengths for windows whose floating-point spectrum is unreliable, and the re-solves of every
# logged call without node storage limits.
#   12 nodes, 12/6/4 regions, kappa in {0, 3e-4, 1e-3, 3e-3, 1} (rho 0.01)  -> results/sweep/k<kappa>/12-<R>
#   12 nodes, rho 1 (kappa 0)                                               -> results/sweep/rho1.0/12-<R>
#   24 nodes, 24/12/8 regions (rho 0.01, kappa 0)                          -> results/sweep/n24/24-<R>
# Usage: PROCS=14 bash scripts/run_sweep.sh [episodes|strengths|limits|all]   (default all)
set -euo pipefail
source "$(dirname "$0")/common.sh"
PROCS=${PROCS:-8}
G=$RES/sweep
STAGE=${1:-all}
episodes() {
  run() { D=$1; shift; mkdir -p "$D"
    $PY "$ROOT/experiments/episodes.py" --configs H3b1 --modes tracking bands --seeds 8 --procs "$PROCS" \
      --band-rel 0.02 --no-recovery --out "$D" "$@" > "$D/run.log" 2>&1; log "$G" "episodes $D done"; }
  for K in 0.0 0.0003 0.001 0.003 1.0; do for R in 6 4 12; do run "$G/k$K/12-$R" --nodes 12 --regions $R --kappa $K; done; done
  for R in 6 4 12; do run "$G/rho1.0/12-$R" --nodes 12 --regions $R --rho 1.0; done
  for R in 8 12 24; do run "$G/n24/24-$R" --nodes 24 --regions $R --edge-prob 0.0717; done
}
strengths() {
  for D in "$G"/k*/12-* "$G"/rho1.0/12-* "$G"/n24/24-*; do
    $PY "$ROOT/experiments/sweep_exact_strength.py" "$D" 2 "$PROCS" >> "$D/exact.log" 2>&1; log "$G" "strengths $D done"
  done
}
limits() {
  for D in "$G"/k*/12-6 "$G"/k*/12-4 "$G"/rho1.0/12-6 "$G"/rho1.0/12-4 "$G"/n24/24-12 "$G"/n24/24-8; do
    $PY "$ROOT/experiments/limits_removed.py" --grid "$D" --procs "$PROCS" > "$D/relax.log" 2>&1; log "$G" "limits removed $D done"
  done
}
case $STAGE in
  episodes) episodes ;; strengths) strengths ;; limits) limits ;;
  all) episodes; strengths; limits ;;
  *) echo "stage must be episodes | strengths | limits | all" >&2; exit 2 ;;
esac
