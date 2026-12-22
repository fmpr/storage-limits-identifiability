set -u
# Outlet reserve (Section 4.4, Table 3): outlets kept off their floors by a reserve of depth M, on the connected-region
# networks. Reserve arm: $G/<arm>/k0.0/12-<R>/ ; the connected-region baseline is read from $BASE and never written to.
# Cells: connected 12/6, connected 12/4, connected_outlet 12/4 (read); random 12/6, 12/4 (described). Seeds 100-115, kappa 0, rho 0.01,
# H3b1, tracking only, no recovery, outlet reserve M (default 300), the connected-region regime otherwise (band-rel 0.02).
# Stages, one call each: id | controls (reserve: all, interior, outlet_ceiling; baseline: outlet_floor into $BCTL, tracking only) |
#   strengths (flint) | attribution (seeds 100-103, every anchor, the three read cells + random) | contact (baseline replay).
# Usage: PROCS=14 bash scripts/run_outlets.sh <stage>      exit status 1 if any cell failed. Needs results/connected first.
# Every step writes <out>/.done-<step> only when it exits 0. A finished step is skipped; an output that exists WITHOUT its marker
# (a partial or killed run) stops that cell until you delete it by hand or set FORCE=1. Logs are appended, never truncated.
source "$(dirname "$0")/common.sh"
G=${G:-$RES/outlets}
BASE=${BASE:-$RES/connected}
BCTL=${BCTL:-$RES/outlets-base-controls}   # a sibling of $G: the two roots must not nest
M=${M:-300}
SEEDS=${SEEDS:-100-115}   # a smoke test sets SEEDS and ONLY ("connected 6") and its own G / BCTL
ONLY=${ONLY:-}
ATTR_SEEDS=${ATTR_SEEDS:-100-103}
PROCS=${PROCS:-14}
FORCE=${FORCE:-0}
PYA=${PYA:-"$PY -u"}
PYF=${PYF:-"$PY -u"}
STAGE=${1:-}
case $STAGE in id|controls|strengths|attribution|contact) ;; *) echo "stage must be id | controls | strengths | attribution | contact" >&2; exit 2 ;; esac
# the three roots must be disjoint (neither equal nor nested, symlinks resolved): no output may land inside the logged baseline
under() { case "$(realpath -m "$1")/" in "$(realpath -m "$2")"/*) return 0 ;; esac; return 1; }
for A in "$G" "$BCTL"; do
  if under "$A" "$BASE" || under "$BASE" "$A"; then echo "$A overlaps the baseline grid $BASE: refusing" >&2; exit 2; fi
done
if under "$G" "$BCTL" || under "$BCTL" "$G"; then echo "G and BCTL overlap: refusing" >&2; exit 2; fi
# one launcher at a time per grid (the done-marker check and the write are not atomic otherwise)
mkdir -p "$G" "$BCTL"; exec 9> "$G/.lock"; flock -n 9 || { echo "another run_outlets.sh holds $G/.lock" >&2; exit 2; }
exec 8> "$BCTL/.lock"; flock -n 8 || { echo "another run_outlets.sh holds $BCTL/.lock" >&2; exit 2; }
FFLAG=; [ "$FORCE" = 1 ] && FFLAG=--force
SIG="M=$M SEEDS=$SEEDS ATTR_SEEDS=$ATTR_SEEDS build=$(cd $ROOT && cat experiments/*.py scripts/*.sh rhplan/*.py | sha256sum | cut -c1-16)"
[ "$STAGE" != strengths ] || $PY -c "import flint" 2>/dev/null || { echo "strengths need python-flint: no fallback" >&2; exit 2; }
log() { echo "$(date '+%d %b %H:%M') $*" >> $G/status; }
mkdir -p $G
cells() {  # arm R
  echo "connected 6"; echo "connected 4"; echo "connected_outlet 4"; echo "random 6"; echo "random 4"
}
# step <dir> <name> <output file to guard> <log> -- command...   (skip if done; refuse a partial output; mark on success)
step() {
  local dir=$1 name=$2 out=$3 lg=$4; shift 4
  under "$dir" "$BASE" && { echo "$(date '+%d %b %H:%M') $name $dir REFUSED: resolves inside the baseline grid" >> $G/status; return 3; }
  if [ -e "$dir/.done-$name" ]; then
    # a marker counts only with its output present and the same reserve, seeds and build that wrote it
    local real=1  # a .jsonl output must hold at least one record with windows or detail (a stub like "{}" does not count)
    case "$out" in *.jsonl) grep -qE '"(windows|detail)"' "$out" 2>/dev/null || real=0 ;; esac
    if [ -s "$out" ] && [ "$real" = 1 ] && [ "$(cat "$dir/.done-$name")" = "$SIG" ]; then
      echo "$(date '+%d %b %H:%M') $name $dir already done ($SIG), skipped" >> $G/status; return 0
    fi
    echo "$(date '+%d %b %H:%M') $name $dir REFUSED: marker $(cat "$dir/.done-$name") does not match $SIG or the output is missing" >> $G/status
    [ "$FORCE" = 1 ] || return 3
  fi
  if [ "$FORCE" != 1 ] && [ -s "$out" ]; then
    echo "$out exists without $dir/.done-$name (a partial or killed run, or an older build): delete it by hand or set FORCE=1" >> $lg
    echo "$(date '+%d %b %H:%M') $name $dir REFUSED: partial output $out" >> $G/status
    return 3
  fi
  "$@" >> $lg 2>&1 && echo "$SIG" > "$dir/.done-$name"
}
RC=0
NCELLS=0
while read ARM R; do
  NCELLS=$((NCELLS + 1))
  D=$G/$ARM/k0.0/12-$R
  B=$BASE/$ARM/k0.0/12-$R
  BC=$BCTL/$ARM/k0.0/12-$R
  if under "$D" "$BASE" || under "$BC" "$BASE"; then log "$STAGE $D REFUSED: resolves inside the baseline grid"; RC=1; continue; fi
  mkdir -p $D
  case $STAGE in
    id) step $D id $D/episodes.jsonl $D/run.log $PYA $ROOT/experiments/episodes.py --configs H3b1 --modes tracking --seed-list $SEEDS --procs $PROCS \
          --band-rel 0.02 --no-recovery --nodes 12 --regions $R --kappa 0.0 --partition $ARM --outlet-reserve $M --out $D $FFLAG ;;
    controls)
      [ -s $D/episodes.jsonl ] && [ "$(cat $D/.done-id 2>/dev/null)" = "$SIG" ] || {
        echo "$(date '+%d %b %H:%M') controls $D: identification not finished by this build ($SIG): run the id stage first" >> $G/status; RC=1; continue; }
      step $D relax $D/relax.jsonl $D/relax.log $PYA $ROOT/experiments/limits_removed.py --grid $D --procs $PROCS --release all $FFLAG &&
      step $D relax_interior $D/relax_interior.jsonl $D/relax_interior.log $PYA $ROOT/experiments/limits_removed.py --grid $D --procs $PROCS --release interior $FFLAG &&
      step $D relax_outlet_ceiling $D/relax_outlet_ceiling.jsonl $D/relax_outlet_ceiling.log $PYA $ROOT/experiments/limits_removed.py --grid $D --procs $PROCS --release outlet_ceiling $FFLAG &&
      { [ "$ARM" = "random" ] || { mkdir -p $BC && step $BC relax_outlet_floor $BC/relax_outlet_floor.jsonl $BC/relax_outlet_floor.log $PYA $ROOT/experiments/limits_removed.py \
              --grid $B --procs $PROCS --release outlet_floor --tracking-only --out $BC $FFLAG; }; } ;;
    strengths) $PYF $ROOT/experiments/sweep_exact_strength.py $D 2 $PROCS >> $D/exact.log 2>&1 ;;  # resumable: complete episodes skipped, partial refused by the script
    attribution)
      step $D attribution $D/attribution.jsonl $D/attribution.log $PYF $ROOT/experiments/prop_constraint.py attribution k0.0/12-$R $ARM $D $ATTR_SEEDS $D/attribution.jsonl $PROCS ;;
    contact)
      mkdir -p $BC
      step $BC contact $BC/contact_baseline.json $BC/contact.log $PYA $ROOT/experiments/outlets_contact.py $B $BC/contact_baseline.json $PROCS $FFLAG ;;
  esac
  if [ $? -eq 0 ]; then log "$STAGE $D done"; else log "$STAGE $D FAILED"; RC=1; fi
done < <(cells | { [ -z "$ONLY" ] && cat || grep -x "$ONLY"; })
[ $NCELLS -gt 0 ] || { log "stage $STAGE: ONLY='$ONLY' matched no cell"; RC=2; }
log "stage $STAGE finished (status $RC)"
exit $RC
