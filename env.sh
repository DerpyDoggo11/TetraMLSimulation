# Source before running training/rendering:  source env.sh
# Sets up the GPU/EGL environment for MJX + Brax on this NixOS box.

# --- MuJoCo rendering backend (headless -> EGL via the NVIDIA driver) ---
export MUJOCO_GL=egl

# --- XLA / GPU memory (4 GB per card: leave headroom for the EGL renderer) ---
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
export XLA_PYTHON_CLIENT_PREALLOCATE=true

# --- Pascal (sm_61) cuDNN: the conv autotuner can't find a working engine for the
#     policy's 1-D conv, so disable strict picking and use a reliable fallback. ---
export XLA_FLAGS="--xla_gpu_strict_conv_algorithm_picker=false"

# --- NixOS: the NVIDIA driver (libcuda.so + libEGL) lives here, not in /usr ---
export LD_LIBRARY_PATH=/run/opengl-driver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

# --- Use BOTH GPUs by default. To pin to a single card (e.g. if multi-GPU
#     gives trouble, or to run two independent experiments), set before sourcing:
#        CUDA_VISIBLE_DEVICES=0 source env.sh
# (left unset here so JAX sees both cards)

# --- Activate the project venv if it exists ---
_here="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
if [ -f "$_here/.venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$_here/.venv/bin/activate"
  echo "venv active: $(python --version 2>&1)  |  MUJOCO_GL=$MUJOCO_GL  mem_frac=$XLA_PYTHON_CLIENT_MEM_FRACTION"
else
  echo "No .venv yet. Create it:  uv venv && uv pip install -r requirements.txt"
fi
