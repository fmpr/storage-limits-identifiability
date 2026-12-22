#!/bin/bash
# Alias test (Supplement E.3), one case at a time. Reads the start-strategy records in results/start-div-full and
# results/start-div-econtrols.
# Usage: bash scripts/run_alias_test.sh CASE [OUT] [PROCS]   (CASE 1-8; OUT default results/alias-test; resumes within one OUT)
# Assemble all finished cases:  python experiments/alias_test.py assemble --out OUT
set -u
CASE=${1:?case 1-8}
source "$(dirname "$0")/common.sh"
OUT=${2:-$RES/alias-test}
PROCS=${3:-3}
mkdir -p "$OUT"
cd "$ROOT/experiments"
$PY -u alias_test.py run "$CASE" --out "$OUT" --procs "$PROCS" >> "$OUT/case$CASE.log" 2>&1
