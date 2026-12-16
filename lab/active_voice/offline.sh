#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for stage in fit choose grade; do
 python -m lab.active_voice.offline "$1" "$2" "$stage" "${3:-}"
 PRIOR=$(python - "$1/$2/$stage-receipt.json" <<'PY'
import hashlib,json,sys
print(hashlib.sha256(json.dumps(json.load(open(sys.argv[1])),sort_keys=True,allow_nan=False).encode()).hexdigest())
PY
 )
 export PRIOR
done
