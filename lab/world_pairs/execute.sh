#!/usr/bin/env bash
# Run one mode (smoke or trial) from a clean repository root. Limit memory outside: ulimit -v 2097152.
set -euo pipefail
root=${1:?absolute output directory}; mode=${2:?smoke or trial}; shift 2  # extra args are Hydra overrides, e.g. experiment=followup
[[ $root = /* && ! -e $root/$mode && ( $mode = smoke || $mode = trial ) ]]
export PYTHONPATH="$PWD:$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HYDRA_FULL_ERROR=1
mkdir -p "$root"
for stage in prepare practice read grade; do
 .venv/bin/python -m lab.world_pairs.run root="$root" mode="$mode" stage="$stage" "$@"
done
