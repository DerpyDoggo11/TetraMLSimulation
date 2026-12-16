#!/usr/bin/env bash
# Launch a scaled-up training run on a single rented GPU. Checkpoints + progress land in runs/<name>,
# which you should put on the instance's PERSISTENT volume so nothing is lost if the box restarts.
# Usage:   bash vast/run.sh [n_nodes] [out_name]
#   bash vast/run.sh 9  n9      # 9-node robot  (default)
#   bash vast/run.sh 12 n12     # 12-node robot
set -euo pipefail
cd "$(dirname "$0")/.."
source vast/env-vast.sh

NODES="${1:-9}"
OUT="runs/${2:-n$NODES}"
mkdir -p "$OUT"

# Big-GPU scale-up (24 GB). 2048 parallel envs = ~8x the Pascal run -> much stronger/faster PPO.
export TETRA_ENVS="${TETRA_ENVS:-2048}"
export TETRA_BATCH="${TETRA_BATCH:-2048}"
export TETRA_MINIBATCHES="${TETRA_MINIBATCHES:-32}"

echo "training $NODES-node robot -> $OUT  (envs=$TETRA_ENVS batch=$TETRA_BATCH)"
# Warm-starts from $OUT/orbax_latest automatically if present (so you can stop/resume).
CUDA_VISIBLE_DEVICES=0 python train_curriculum.py \
  --nodes "$NODES" --out "$OUT" --envs "$TETRA_ENVS" \
  2>&1 | tee -a "$OUT/train.log"
