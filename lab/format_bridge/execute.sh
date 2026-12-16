#!/bin/bash
set -euo pipefail
root=$1;export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD:$PWD/src"
if [ "$2" = fixture ];then modes=smoke;flag=true;else test "$2" = real; modes='smoke trial';flag=false;fi
for mode in $modes;do
 for k in fit predict grade;do
   python -m lab.format_bridge.offline mode=${mode}_$k root="$root" +tiny=$flag
   PRIOR=$(python -c "import json,hashlib;print(hashlib.sha256(json.dumps(json.load(open('$root/$mode/$k/receipt.json')),sort_keys=True,allow_nan=False).encode()).hexdigest())");export PRIOR;echo "$PRIOR" > "$root/$mode/$k.sha"
 done
done
