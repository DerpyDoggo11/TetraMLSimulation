#!/usr/bin/env bash
# Max both GPUs: train the 9-node robot on GPU0 and the 12-node on GPU1 (two independent runs —
# one run can't span both GPUs on this Pascal hardware). Videos render on the CPU so neither GPU is
# stolen from training, and a live password-gated dashboard is exposed via a Cloudflare Tunnel.
# Set a password first:  export DASH_PASSWORD=yourpassword
# Override via env, e.g.:  NODES0=9 NODES1=12 STEPS=60000000 ./launch.sh
set -uo pipefail
cd "$(dirname "$0")"
HERE="$(pwd)"

NODES0="${NODES0:-9}"
NODES1="${NODES1:-12}"
STEPS="${STEPS:-40000000}"
ENVS="${ENVS:-256}"
RUNS="${RUNS:-runs}"
PORT="${PORT:-8787}"
INTERVAL="${INTERVAL:-300}"        # seconds between rendered videos
SESSION="${SESSION:-tetra}"

command -v tmux >/dev/null || { echo "tmux not found"; exit 1; }
if [ -z "${DASH_PASSWORD:-}" ]; then
  echo "Set a dashboard password first:  export DASH_PASSWORD=yourpassword   then re-run ./launch.sh"; exit 1
fi
command -v cloudflared >/dev/null || {
  echo "cloudflared not found. Add it to /etc/nixos/configuration.nix and 'sudo nixos-rebuild switch'"
  echo "(see INSTRUCTIONS.md), then re-run ./launch.sh"; exit 1; }
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already running — attach:  tmux attach -t $SESSION"; exit 1
fi

# per-run dir + meta (name, nodes, demo-video target as an OFFSET from the start, outside the body)
mk_run() { mkdir -p "$RUNS/$1/videos"; printf '{"name":"%s","nodes":%s,"target":%s}\n' "$3" "$2" "$4" > "$RUNS/$1/meta.json"; }
mk_run "n$NODES0" "$NODES0" "${NODES0}-node" "[0.30,0,0.02]"
mk_run "n$NODES1" "$NODES1" "${NODES1}-node" "[0.45,0,0.02]"

# GPU0: train NODES0
tmux new-session -d -s "$SESSION" -n "train$NODES0" -c "$HERE"
tmux send-keys -t "$SESSION:train$NODES0" \
  "CUDA_VISIBLE_DEVICES=0 bash -c 'source env.sh; python snake_rl.py --nodes $NODES0 --steps $STEPS --envs $ENVS --out $RUNS/n$NODES0'" C-m

# GPU1: train NODES1
tmux new-window -t "$SESSION" -n "train$NODES1" -c "$HERE"
tmux send-keys -t "$SESSION:train$NODES1" \
  "CUDA_VISIBLE_DEVICES=1 bash -c 'source env.sh; python snake_rl.py --nodes $NODES1 --steps $STEPS --envs $ENVS --out $RUNS/n$NODES1'" C-m

# CPU: render videos for every run (keeps both GPUs 100% on training)
tmux new-window -t "$SESSION" -n render -c "$HERE"
tmux send-keys -t "$SESSION:render" \
  "bash -c 'source env.sh; JAX_PLATFORMS=cpu MUJOCO_GL=egl python render_loop.py --runs-root $RUNS --interval $INTERVAL'" C-m

# live server + Cloudflare quick tunnel (prints the public https URL)
tmux new-window -t "$SESSION" -n serve -c "$HERE"
tmux send-keys -t "$SESSION:serve" \
  "source env.sh; DASH_PASSWORD='$DASH_PASSWORD' python server.py --web web --runs-root $RUNS --port $PORT >/tmp/tetra-server.log 2>&1 & sleep 2; cloudflared tunnel --url http://localhost:$PORT" C-m

echo "Started tmux '$SESSION':  train$NODES0->GPU0  train$NODES1->GPU1  render(CPU)  serve+tunnel."
echo "Public URL: tmux attach -t $SESSION  then Ctrl-b 3 (serve window) -> https://<random>.trycloudflare.com"
echo "Stop all: tmux kill-session -t $SESSION"
