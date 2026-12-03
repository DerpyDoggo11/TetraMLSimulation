#!/usr/bin/env bash
# Set-point DRL training on GPU0 + dashboard publisher on GPU1, in one tmux session.
# Override any default via env var, e.g.:  STEPS=60000000 TARGET="0.1 0.1 0.02" ./launch.sh
set -uo pipefail
cd "$(dirname "$0")"
HERE="$(pwd)"

NODES="${NODES:-9}"
STEPS="${STEPS:-40000000}"
ENVS="${ENVS:-256}"
TARGET="${TARGET:-0.3 0 0.02}"    # demo-video target as an OFFSET from the robot's start (training uses
                                  # random targets 0.20-0.40 m out); 0.3 m ahead sits clearly outside the body
OUT="${OUT:-runs/current}"
REPO="${REPO:-$HOME/tetra-dashboard}"
INTERVAL="${INTERVAL:-300}"       # seconds between published videos
SESSION="${SESSION:-tetra}"

command -v tmux >/dev/null || { echo "tmux not found"; exit 1; }
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already running — attach with:  tmux attach -t $SESSION"
  exit 1
fi
mkdir -p "$OUT"

# window 1: PPO training, pinned to GPU0
tmux new-session -d -s "$SESSION" -n train -c "$HERE"
tmux send-keys -t "$SESSION:train" \
  "CUDA_VISIBLE_DEVICES=0 bash -c 'source env.sh; python snake_rl.py --nodes $NODES --steps $STEPS --envs $ENVS --target $TARGET --out $OUT'" C-m

# window 2: dashboard publisher, pinned to the otherwise-idle GPU1
tmux new-window -t "$SESSION" -n pub -c "$HERE"
tmux send-keys -t "$SESSION:pub" \
  "CUDA_VISIBLE_DEVICES=1 bash -c 'source env.sh; python publish.py --out $OUT --repo \"$REPO\" --nodes $NODES --target $TARGET --interval $INTERVAL'" C-m

echo "Started tmux session '$SESSION':  train -> GPU0,  pub -> GPU1."
echo "  attach:  tmux attach -t $SESSION      (detach: Ctrl-b then d)"
echo "  windows: Ctrl-b 0 = train,  Ctrl-b 1 = publisher"
echo "  dashboard repo: $REPO  (force-pushes branch 'web' every ~${INTERVAL}s -> Cloudflare Pages)"
