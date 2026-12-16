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
if [ "$fixture" = true ];then modes=smoke; teacher=smoke; else modes='smoke trial';teacher=trial;fi
primary(){ (cd "$locked"; PYTHONPATH="$locked:$locked/src" python -m lab.state_map.offline root="$root" mode="${mode}_$1" +tiny="$fixture"); }
for mode in $modes; do
  PRIOR=$(seal "$root/$teacher/teacher/receipt.json");export PRIOR
  for stage in fit predict; do
    primary "$stage"; PRIOR=$(seal "$root/$mode/$stage/receipt.json")
    python -m lab.state_math.run root="$root" mode="$mode" stage="$stage" fixture="$fixture"
    MATH_PRIOR=$(seal "$root/$mode/math/$stage/receipt.json");export MATH_PRIOR
  done
  printf '%s\n%s\n' "$PRIOR" "$MATH_PRIOR" >"$root/$mode/both.sha"
  primary grade
  python -m lab.state_math.run root="$root" mode="$mode" stage=grade fixture="$fixture"
done
