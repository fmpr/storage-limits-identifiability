set -u
# Connected regions (Section 4.4, Table 3): random and connected partitions of 16 new 12-node networks.
# Layout: $G/<arm>/k<kappa>/12-<R>/  with one partition arm per directory (the passes refuse a mix, and refuse to
# overwrite a finished cell: episodes and limits_removed exit if their output exists, sweep_exact_strength refuses
# partial or stale rows).
#   arms: random (all networks), connected (12/6 and 12/4), connected_outlet (12/4 only; no 12/6 network has an outlet
#   in every region: 4 outlets, 6 regions). Seeds 100-115 (explicit list). Regimes kappa 0 and 3e-3, band 2%, no recovery.
# Stages, one call each: id (episodes) | controls (limits_removed) | strengths (flint) | attribution (prop_constraint,
#   seeds 100-103, kappa 0 cells at 12/4 and 12/6, connected and random arms, every anchor).
# Usage: PROCS=14 bash scripts/run_connected.sh <stage>      exit status 1 if any cell failed. Run the stages in order.
source "$(dirname "$0")/common.sh"
G=${G:-$RES/connected}
SEEDS=100-115
PROCS=${PROCS:-14}
PYA="$PY -u"
PYF="$PY -u"
STAGE=${1:-}
case $STAGE in id|controls|strengths|attribution) ;; *) echo "stage must be id | controls | strengths | attribution" >&2; exit 2 ;; esac
log() { echo "$(date '+%d %b %H:%M') $*" >> $G/status; }
mkdir -p $G
cells() {  # prints: arm kappa R
  for K in 0.0 0.003; do
    for R in 6 4; do echo "random $K $R"; echo "connected $K $R"; done
    echo "connected_outlet $K 4"
  done
}
RC=0
while read ARM K R; do
  D=$G/$ARM/k$K/12-$R
  mkdir -p $D
  case $STAGE in
    id) $PYA $ROOT/experiments/episodes.py --configs H3b1 --modes tracking bands --seed-list $SEEDS --procs $PROCS \
          --band-rel 0.02 --no-recovery --nodes 12 --regions $R --kappa $K --partition $ARM --out $D > $D/run.log 2>&1 ;;
    controls) $PYA $ROOT/experiments/limits_removed.py --grid $D --procs $PROCS > $D/relax.log 2>&1 ;;
    strengths) $PYF $ROOT/experiments/sweep_exact_strength.py $D 2 $PROCS >> $D/exact.log 2>&1 ;;
    attribution)
      [ "$K" = "0.0" ] && [ "$ARM" != "connected_outlet" ] || continue
      $PYF $ROOT/experiments/prop_constraint.py attribution k0.0/12-$R $ARM $D 100-103 $D/attribution.jsonl $PROCS > $D/attribution.log 2>&1 ;;
  esac
  if [ $? -eq 0 ]; then log "$STAGE $D done"; else log "$STAGE $D FAILED"; RC=1; fi
done < <(cells)
log "stage $STAGE finished (status $RC)"
exit $RC
