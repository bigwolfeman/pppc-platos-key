#!/usr/bin/env bash
# use an unmodified checkout of the primary study under $2, same interpreter
set -euo pipefail
root=$1; locked=$2; fixture=${3:-false}; here=$PWD
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONPATH="$here:$here/src"
seal(){ python - "$1" <<'PY'
import hashlib,json,sys
print(hashlib.sha256(json.dumps(json.load(open(sys.argv[1])),sort_keys=True,allow_nan=False).encode()).hexdigest())
PY
}
if [ "$fixture" = true ];then modes=smoke; else modes='smoke trial';fi
primary(){ (cd "$locked"; PYTHONPATH="$locked:$locked/src" python -m lab.return_gate.offline root="$root" mode="${mode}_$1" +tiny="$fixture"); }
for mode in $modes; do
  export PRIOR
  for stage in fit predict; do
    primary "$stage"; PRIOR=$(seal "$root/$mode/$stage/receipt.json")
    if [ "$stage" = fit ];then python -m lab.one_return.run root="$root" mode="${mode}_mask"; SINGLE_PRIOR=$(seal "$root/$mode/single/mask/receipt.json");export SINGLE_PRIOR;fi
    python -m lab.one_return.run root="$root" mode="${mode}_$stage"
    SINGLE_PRIOR=$(seal "$root/$mode/single/$stage/receipt.json");export SINGLE_PRIOR
  done
  printf '%s\n%s\n' "$PRIOR" "$SINGLE_PRIOR" >"$root/$mode/both.sha"
  primary grade
  python -m lab.one_return.run root="$root" mode="${mode}_grade"
done
