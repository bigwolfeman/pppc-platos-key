#!/usr/bin/env bash
# Run from a clean repository root. Usage: execute.sh ABS_OUTPUT_DIR smoke|trial. See PROTOCOL.md.
set -euo pipefail
root=${1:?new absolute output directory}; mode=${2:?smoke or trial}
[[ $root = /* && ! -e $root/$mode && ( $mode = smoke || $mode = trial ) ]]
export PYTHONPATH="$PWD:$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-/home/austindewolfe/pppc-platos-key/.venv/bin/python}
mkdir -p "$root"
for stage in train prepare read grade; do
 $PY -m lab.strong_repair.run --root "$root" --mode "$mode" --stage "$stage"
 PRIOR=$($PY - "$root/$mode/$stage/receipt.json" <<'PYX'
import sys
from lab.decision_replay.scorer import digest
from lab.voice_transfer.prepare import read
x = read(__import__("pathlib").Path(sys.argv[1])); assert x['passed']
print(digest(x))
PYX
 )
 export PRIOR
 echo "$PRIOR" >"$root/$mode-$stage.sha"
done
