#!/usr/bin/env bash
# TEACHER_BANK points at verified active_voice archive workspace, before GPU only.
set -euo pipefail
root=$1;stage=$2
export PYTHONPATH="$PWD:$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [ "$stage" = teacher ];then
 python -m lab.state_map.offline root="$root" mode=trial_teacher
 exit 0
fi
if [ "$stage" = fixture ];then
 python -m lab.state_map.offline root="$root" mode=smoke_teacher +tiny=true
 modes=smoke;teacher=smoke;flag=true
else
 test "$stage" = evaluate
 modes='smoke trial';teacher=trial;flag=false
fi
seal(){ python - "$1" <<'PY'
import hashlib,json,sys
print(hashlib.sha256(json.dumps(json.load(open(sys.argv[1])),sort_keys=True,allow_nan=False).encode()).hexdigest())
PY
}
for mode in $modes;do
 PRIOR=$(seal "$root/$teacher/teacher/receipt.json"); export PRIOR
 for part in fit predict grade;do
   python -m lab.state_map.offline root="$root" mode="${mode}_$part" +tiny=$flag
   PRIOR=$(seal "$root/$mode/$part/receipt.json"); echo "$PRIOR" > "$root/$mode/$part.sha"
 done
done
