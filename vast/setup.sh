#!/usr/bin/env bash
# One-shot provisioner for a fresh vast.ai instance (Ubuntu 22.04 + CUDA 12 image).
# Recommended vast image:  pytorch/pytorch  or  nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04
# Run from the project root:   bash vast/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== system libs for headless EGL rendering =="
apt-get update -qq
apt-get install -y -qq libegl1 libgl1-mesa-dri libglib2.0-0 ffmpeg git curl >/dev/null

echo "== uv (fast python package manager) =="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "== venv + deps (jax[cuda12]==0.4.38 runs on sm_89 too) =="
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt

echo "== verify GPU is visible to JAX =="
.venv/bin/python - <<'PY'
import jax
print("jax", jax.__version__, "devices:", jax.devices())
assert any(d.platform == "gpu" for d in jax.devices()), "no GPU seen by JAX!"
PY
echo "== OK. Launch training with:  bash vast/run.sh =="
