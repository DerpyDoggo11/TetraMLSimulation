# Source before training on a vast.ai GPU:  source vast/env-vast.sh
# Modern-GPU (e.g. RTX 4090, sm_89) environment. NONE of the NixOS/Pascal hacks from the
# local env.sh are needed here: real cuDNN convs work, drivers live in standard paths.

export MUJOCO_GL=egl                              # headless rendering (vast images ship EGL/mesa)
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.90        # 24 GB card -> give XLA most of it
export XLA_PYTHON_CLIENT_PREALLOCATE=true
# NOTE: deliberately NO XLA_FLAGS conv-picker override (that was a Pascal cuDNN workaround).

_here="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
if [ -f "$_here/.venv/bin/activate" ]; then
  source "$_here/.venv/bin/activate"
  echo "venv active: $(python --version 2>&1)  |  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
else
  echo "No .venv yet. Run:  bash vast/setup.sh"
fi
