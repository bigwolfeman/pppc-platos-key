#!/usr/bin/env bash
# Run from a clean repository root with the project Python and pinned local benchmark. See PROTOCOL.md.
set -euo pipefail
root=${1:?new absolute output directory}; mode=${2:?smoke or trial}
[[ $root = /* && ! -e $root/$mode && ( $mode = smoke || $mode = trial ) ]]
export PYTHONPATH="$PWD:$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HYDRA_FULL_ERROR=1
mkdir -p "$root"
for stage in prepare practice choose grade; do
 python -m lab.close_call.run root="$root" mode="$mode" stage="$stage"
 path="$root/$mode/$stage/receipt.json"
 PRIOR=$(python - "$path" <<'PY'
import hashlib,json,sys
x=json.load(open(sys.argv[1]));assert x['passed']
print(hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False).encode()).hexdigest())
PY
 )
 export PRIOR
 echo "$PRIOR" >"$root/$mode-$stage.sha"
done
