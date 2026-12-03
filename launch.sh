#!/usr/bin/env bash
# Live dashboard path: training on GPU0, video renderer on GPU1, and a local server exposed
# through a Cloudflare Tunnel (truly live, private, no build quota).
# Set a password first:  export DASH_PASSWORD=yourpassword
# Override defaults via env, e.g.:  STEPS=60000000 TARGET="0.1 0.1 0.02" ./launch.sh
set -uo pipefail
cd "$(dirname "$0")"
HERE="$(pwd)"

NODES="${NODES:-9}"
STEPS="${STEPS:-40000000}"
ENVS="${ENVS:-256}"
TARGET="${TARGET:-0.3 0 0.02}"     # demo-video target as an OFFSET from the robot's start (outside the body)
OUT="${OUT:-runs/current}"
VIDEOS="$OUT/videos"
PORT="${PORT:-8787}"
INTERVAL="${INTERVAL:-300}"        # seconds between rendered videos
SESSION="${SESSION:-tetra}"

command -v tmux >/dev/null || { echo "tmux not found"; exit 1; }
if [ -z "${DASH_PASSWORD:-}" ]; then
  echo "Set a dashboard password first:  export DASH_PASSWORD=yourpassword   then re-run ./launch.sh"; exit 1
fi
command -v cloudflared >/dev/null || {
  echo "cloudflared not found. Add it to /etc/nixos/configuration.nix systemPackages and run"
  echo "'sudo nixos-rebuild switch' (see INSTRUCTIONS.md), then re-run ./launch.sh"; exit 1; }
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already running — attach:  tmux attach -t $SESSION"; exit 1
fi
mkdir -p "$VIDEOS"

# window 1: PPO training on GPU0
tmux new-session -d -s "$SESSION" -n train -c "$HERE"
tmux send-keys -t "$SESSION:train" \
  "CUDA_VISIBLE_DEVICES=0 bash -c 'source env.sh; python snake_rl.py --nodes $NODES --steps $STEPS --envs $ENVS --target $TARGET --out $OUT'" C-m

# window 2: video renderer on the otherwise-idle GPU1
tmux new-window -t "$SESSION" -n render -c "$HERE"
tmux send-keys -t "$SESSION:render" \
  "CUDA_VISIBLE_DEVICES=1 bash -c 'source env.sh; python render_loop.py --out $OUT --videos $VIDEOS --nodes $NODES --target $TARGET --interval $INTERVAL'" C-m

# window 3: live server + Cloudflare quick tunnel (prints the public https URL)
tmux new-window -t "$SESSION" -n serve -c "$HERE"
tmux send-keys -t "$SESSION:serve" \
  "source env.sh; DASH_PASSWORD='$DASH_PASSWORD' python server.py --web web --out $OUT --videos $VIDEOS --nodes $NODES --target $TARGET --port $PORT >/tmp/tetra-server.log 2>&1 & sleep 2; cloudflared tunnel --url http://localhost:$PORT" C-m

echo "Started tmux '$SESSION':  train->GPU0  render->GPU1  serve+tunnel."
echo "Get your public URL from the serve window:  tmux attach -t $SESSION  then Ctrl-b 3"
echo "(look for  https://<random>.trycloudflare.com  — open it, enter your password)."
echo "Detach: Ctrl-b d.   Stop all: tmux kill-session -t $SESSION"
