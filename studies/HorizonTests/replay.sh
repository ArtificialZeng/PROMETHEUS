#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results
for name in probe cone audit decision exact enclose noise rescue holdout sharpness verify_all; do
    python "scripts/${name}.py"
done
