#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=$1;mode=$2
if [ "$3" = pre ]; then steps=(stage first resume predict); else steps=(report); PRIOR=$(cat "$root/$mode/stream/predict.sha"); export PRIOR; fi
for stage in "${steps[@]}";do
 python -m lab.stream_voice.run root="$root" mode="$mode" stage="$stage"
 PRIOR=$(python - "$root/$mode/stream/$stage/receipt.json" <<'PY'
import hashlib,json,sys
print(hashlib.sha256(json.dumps(json.load(open(sys.argv[1])),sort_keys=True,allow_nan=False).encode()).hexdigest())
PY
 );export PRIOR; echo "$PRIOR" >"$root/$mode/stream/$stage.sha"
done
