#!/usr/bin/env bash
# J12 E14c: NORST, one MATLAB process per video, N in parallel (single-threaded each).
#   bash experiments/baselines/j12_norst_queue.sh <N> <max_cells> <out root (Windows path)> <category/video> ...
# Uses the operator form of NORST's CGLS step (params.cgls_operator, J12 §2).
set -u
N=$1; CELLS=$2; OUT=$3; shift 3
PKG=$(cd "$(dirname "$0")/../.." && pwd)
DATA=$(cygpath -w "$PKG/../data")
BL=$(cygpath -w "$PKG/experiments/baselines")
MATLAB="/c/Program Files/MATLAB/R2024a/bin/matlab.exe"
run() {
  cv=$1; tag=${cv//\//_}
  "$MATLAB" -batch "maxNumCompThreads(1); addpath('$BL'); t0 = tic; run_baseline('norst', '$DATA\cdnet2014\dataset/$cv', '$OUT', '$DATA\baselines', struct('max_cells', $CELLS, 'native_only', true, 'cgls_operator', true)); fprintf('done in %.0f s\n', toc(t0));" \
    > "$PKG/experiments/results/j12_norst_${CELLS}_${tag}.txt" 2>&1
  echo "done $cv (exit $?)"
}
export -f run; export DATA BL MATLAB PKG OUT CELLS
printf '%s\n' "$@" | xargs -P "$N" -I{} bash -c 'run "$@"' _ {}
