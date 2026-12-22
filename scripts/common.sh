# Sourced by the run_*.sh launchers: repository root, results root, Python, single-threaded BLAS.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RES=${RHPLAN_RESULTS:-$ROOT/results}
PY=${PY:-python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1   # multithreaded BLAS can change the last bits of a solve
log() { mkdir -p "$1"; echo "$(date '+%F %T') ${*:2}" | tee -a "$1/status"; }
