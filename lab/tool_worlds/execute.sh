#!/usr/bin/env bash
# Run from the repository root with the project Python. See PROTOCOL.md. Usage: execute.sh ARCHIVES ROOT smoke|trial|followup
set -euo pipefail
arch=${1:?directory with the pinned archives}; root=${2:?new output directory}; mode=${3:?smoke or trial}
[[ $mode = smoke || $mode = trial || $mode = followup ]]
export PYTHONPATH="$PWD:$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ulimit -v 2097152
for stage in prepare calibrate choose grade report; do
  python -m lab.tool_worlds.run mode="$mode" stage="$stage" archives="$arch" root="$root"
done
