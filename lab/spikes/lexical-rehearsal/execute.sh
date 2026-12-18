#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
root=$1; mode=$2
for stage in fit predict grade; do
  python -m lab.rehearsal_transfer.run root="$root" mode="$mode" stage="$stage" +encoder=lexical
  PREV=$(sha256sum "$root/$mode/$stage/receipt.json" | cut -d' ' -f1); export PREV
  echo "$PREV" >"$root/$mode/$stage.sha"
done
