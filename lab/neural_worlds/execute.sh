#!/bin/sh
# Usage: lab/neural_worlds/execute.sh qualify|smoke|trial   (single CPU thread, 2 GB address limit not enforced by torch)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")/../.." && .venv/bin/python -m lab.neural_worlds.run mode="$1"
