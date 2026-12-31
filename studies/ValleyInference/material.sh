#!/usr/bin/env bash
# From the package root. Requires ASE, serial GPAW with setups and POSIX fork.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs results
while read -r mat n cut vac nb; do
  tag="${mat}_${n}_${cut}_${vac}_${nb}"
  python ground.py "$mat" "$n" "$cut" "$vac" "$nb"
  python prep.py "$tag"
done <cases.txt
for mat in WSe2 WS2;do
  python relax.py "$mat"
  python prep.py "${mat}_9_450_8_36R"
done
for tag in WSe2_6_360_8_28 WSe2_9_450_8_36 WSe2_12_450_8_36 WSe2_9_450_8_36R WS2_6_360_8_28 WS2_9_450_8_36;do
  python bse.py "$tag" 20 22 2 2
  python qfix.py "${tag}_B20_22_2_2"
done
python bse.py WSe2_6_360_8_28 35 24 4 4
python qfix.py WSe2_6_360_8_28_B35_24_4_4
python cross.py
