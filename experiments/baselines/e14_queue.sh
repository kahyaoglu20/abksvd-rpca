#!/usr/bin/env bash
# J11 E14(b): MATLAB baseline runs at <= 80 000 cells (native masks only), N jobs in parallel.
#   bash experiments/baselines/e14_queue.sh <N> <job> [<job> ...]
# job = method:lambda:scope   scope = dev | iom | val (dev + IOM) | all ; lambda "-" for GRASTA
# Until 2026-12-03 the dev root was written "...\tune80k\${method}_lam...": bash read "\$" as an
# escaped dollar, so the first runs wrote to tune80k${method}_lam<λ>/<method>_native; those folders
# were moved to tune80k/<method>_lam<λ>/ after the queue (experiments/e14_select.py --fix-paths).
set -u
N=$1; shift
PKG=$(cd "$(dirname "$0")/../.." && pwd)
DATA=$(cygpath -w "$PKG/../data")
BL=$(cygpath -w "$PKG/experiments/baselines")
MATLAB="/c/Program Files/MATLAB/R2024a/bin/matlab.exe"
run() {
  IFS=: read -r method lam scope <<< "$1"
  if [ "$scope" = dev ]; then
    cats="{'baseline','dynamicBackground','cameraJitter','shadow','thermal'}"; root="$DATA\cdnet2014\tune80k/${method}_lam${lam}"
  elif [ "$scope" = iom ]; then
    cats="{'intermittentObjectMotion'}"; root="$DATA\cdnet2014\baselines80k/${method}_lam${lam}"
  elif [ "$scope" = val ]; then
    cats="{'baseline','dynamicBackground','cameraJitter','shadow','thermal','intermittentObjectMotion'}"
    root="$DATA\cdnet2014\baselines80k"
  else
    cats="{'baseline','dynamicBackground','cameraJitter','shadow','thermal','intermittentObjectMotion','badWeather','lowFramerate','nightVideos','PTZ','turbulence'}"
    root="$DATA\cdnet2014\baselines80k"
  fi
  params="struct('max_cells', 80000, 'native_only', true)"
  [ "$lam" != "-" ] && params="struct('lambda', $lam, 'max_cells', 80000, 'native_only', true)"
  "$MATLAB" -batch "maxNumCompThreads(1); addpath('$BL'); run_all('$method', '$DATA\cdnet2014\dataset', '$root', '$DATA\baselines', $cats, $params)" \
    > "$PKG/experiments/results/e14_log_${method}_${lam}_${scope}.txt" 2>&1
  echo "done $1 (exit $?)"
}
export -f run; export DATA BL MATLAB PKG
printf '%s\n' "$@" | xargs -P "$N" -I{} bash -c 'run "$@"' _ {}
