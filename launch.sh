#!/usr/bin/env bash
# Manual run of the dashboard + training MANAGER (normally it runs on boot as the `tetra` systemd
# service — see INSTRUCTIONS.md). Handy for testing without the service. Ctrl-C stops the manager
# and every training/render job it started.
#   export DASH_PASSWORD=yourpassword ; ./launch.sh
set -uo pipefail
cd "$(dirname "$0")"
[ -z "${DASH_PASSWORD:-}" ] && { echo "Set a password first:  export DASH_PASSWORD=yourpassword"; exit 1; }
[ -x .venv/bin/python ] || { echo "No .venv — run: uv venv --python 3.12 && uv pip install -r requirements.txt"; exit 1; }
exec .venv/bin/python server.py --project "$(pwd)" --runs-root runs \
  --nodes0 "${NODES0:-9}" --nodes1 "${NODES1:-12}" --steps "${STEPS:-40000000}" \
  --envs "${ENVS:-256}" --interval "${INTERVAL:-300}" --port "${PORT:-8787}" --autostart
