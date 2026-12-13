#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mpiexec -n 3 ./eamsgd_mnist 2 0.25 0.9
mpiexec -n 5 ./eamsgd_mnist 8 0.25 0.9
mpiexec -n 9 ./eamsgd_mnist 4 0.25 0.9
mpiexec -n 9 ./eamsgd_mnist 8 0.25 0.9
