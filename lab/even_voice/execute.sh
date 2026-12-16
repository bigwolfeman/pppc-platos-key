#!/usr/bin/env bash
# Interleave the sealed activities. The grader is not run until both choice receipts exist.
set -euo pipefail
root=${1:?absolute workspace}; mode=${2:?smoke or trial}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONPATH="$PWD:$PWD/src"
digest(){ python - "$1" <<'PY'
import sys,json,hashlib
print(hashlib.sha256(json.dumps(json.load(open(sys.argv[1])),sort_keys=True,allow_nan=False).encode()).hexdigest())
PY
}
for stage in fit choose;do
 python -m lab.active_voice.offline "$root" "$mode" "$stage" "${3:-}"
 export PRIOR=$(digest "$root/$mode/$stage-receipt.json")
done
orig=$PRIOR
for stage in fit choose;do
 python -m lab.even_voice.run root="$root" mode="$mode" stage="$stage"
 export PRIOR=$(digest "$root/$mode/even/$stage/receipt.json")
done
printf '%s\n%s\n' "$orig" "$PRIOR" >"$root/$mode/both.sha"
PRIOR=$orig python -m lab.active_voice.offline "$root" "$mode" grade "${3:-}"
python -m lab.even_voice.run root="$root" mode="$mode" stage=report
