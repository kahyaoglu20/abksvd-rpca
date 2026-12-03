#!/usr/bin/env bash
# J12 §3-4: the four baselines on a clean dataset in the CDnet layout, one MATLAB process per job.
#   bash experiments/baselines/j12_clean_queue.sh <N> <dataset root> <out root> <job> ...
# job = method:lambda:cells[:skip]   (lambda "-" for GRASTA and NORST; skip = categories left out,
#   joined by "+", J12 §4 amendment 2); masks go to
#   <out root>/<cells>/<method>_native/<category>/<video>/   (native masks only)
# NORST uses the operator form of its CGLS step (J12 §2). Every category folder not skipped is run.
set -u
N=$1; DSU=$2; DS=$(cygpath -w "$2"); OUTR=$3; shift 3
PKG=$(cd "$(dirname "$0")/../.." && pwd)
DATA=$(cygpath -w "$PKG/../data")
BL=$(cygpath -w "$PKG/experiments/baselines")
MATLAB="/c/Program Files/MATLAB/R2024a/bin/matlab.exe"
[ -n "$(ls -d "$DSU"/*/ 2>/dev/null)" ] || { echo "no categories under $DSU"; exit 1; }
run() {
  IFS=: read -r method lam cells skip <<< "$1"
  CATS="{$(ls -d "$DSU"/*/ | xargs -n1 basename | grep -vxF -f <(tr '+' '\n' <<< "${skip:-}" | sed '/^$/d') | sed "s/.*/'&'/" | paste -sd, -)}"
  out=$(cygpath -w "$OUTR/$cells")
  params="struct('max_cells', $cells, 'native_only', true, 'cgls_operator', true"
  [ "$lam" != "-" ] && params="$params, 'lambda', $lam"
  params="$params)"
  "$MATLAB" -batch "maxNumCompThreads(1); addpath('$BL'); run_all('$method', '$DS', '$out', '$DATA\baselines', $CATS, $params)" \
    > "$OUTR/log_${method}_${lam}_${cells}.txt" 2>&1
  echo "done $1 (exit $?)"
}
export -f run; export DS DSU OUTR DATA BL MATLAB
mkdir -p "$OUTR"
printf '%s\n' "$@" | xargs -P "$N" -I{} bash -c 'run "$@"' _ {}
