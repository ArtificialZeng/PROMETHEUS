#!/usr/bin/env bash
# Run from this study directory. Replay and full overwrite the generated results.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs results
case "${1:-check}" in
  check) python verify.py; exit 0;;
  full) bash material.sh;;
  replay) ;;
  *) echo 'choose check, replay, or full' >&2; exit 2;;
esac
for task in optics scatt reader baseline transfer population latch stream repeats sampled cost sign rectangle continuous joint plots verify;do
  echo "Recomputing $task"
  python "$task.py" |tee "runs/replay-$task.log"
done
