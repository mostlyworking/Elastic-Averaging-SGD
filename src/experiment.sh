#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

# Arrays for the parameter grids
taus=(2 4 8)
alphas=(0.125 0.25)
deltas=(0.7 0.9)
workers=(3 5 9)

# Loop over each combination of parameters and run both scripts
for tau in "${taus[@]}"; do
  for alpha in "${alphas[@]}"; do
    for delta in "${deltas[@]}"; do
      for N in "${workers[@]}"; do
        echo "Running eamsgd with tau=$tau, alpha=$alpha, delta=$delta, N=$N"
        mpiexec -n $N ./eamsgd_mnist $tau $alpha $delta
      done
    done
  done
done

for delta in "${deltas[@]}"; do
  echo "Running msgd momentum=$delta"
  ./msgd_mnist $delta
done
