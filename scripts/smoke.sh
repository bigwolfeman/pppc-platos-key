#!/usr/bin/env bash
# End-to-end smoke of every task with tiny sizes. Proves the plumbing, not the science.
#   bash scripts/smoke.sh                       # small models on CPU (models=smoke_small)
#   MODELS=qwen_9b_from_27b bash scripts/smoke.sh   # real models, tiny sizes, on GPUs (gate before wave 1)
set -euo pipefail
cd "$(dirname "$0")/.."
M=${MODELS:-smoke_small}
PY=${PY:-python}
COMMON="models=$M wandb.mode=${WANDB_MODE:-disabled} frame.anchor_mix.web=3 frame.anchor_mix.code=2 frame.anchor_mix.agent=2 frame.per_doc=64 frame.max_len=256 frame.cache_dir=ignored/cache/smoke-maps"
run() { echo "=== $*"; $PY scripts/run.py $COMMON "$@"; }
run task=frame_sweep task.depth_grid=[0.25,0.5] task.anchor_counts=[16,64] task.pca_dims=[16]
run task=key_swap task.n_facts=300 task.depth_grid=[0.25,0.5] task.max_pairs=40 task.max_dark=60 task.batch_size=16
run task=transplant_loss task.depths=[0.25,0.5] task.eval_mix.web=2 task.eval_mix.code=2 task.eval_mix.agent=1 task.max_len=256 task.self_gate_docs=2
run task=consensus_retrieval task.n_pairs=120 task.depths=[0.5] task.n_rel_anchors=32 task.batch_size=16
run task=reader_transfer task.datasets=[hotpot] task.n_per_dataset=12 task.layer_pairs=[[0.25,0.25]] task.min_kept=0 task.n_harm_check=2 task.note_tokens=32
run task=memory_tokens task.n_docs=2 task.q_per_chunk=2 task.chunk_chars=1500 task.steps=3 task.batch=2 task.m=4 task.max_answer=8
echo "smoke ok"
