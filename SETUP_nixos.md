# Running TetraMLSimulation on this NixOS box (2× GTX 1050 Ti)

## One-time setup
```bash
cd ~/Projects/TetraMLSimulation
uv venv                                   # creates .venv (Python 3.x)
uv pip install -r requirements.txt        # pinned, Pascal-safe CUDA-12 stack
```

## Every session
```bash
source env.sh        # activates .venv + sets MUJOCO_GL=egl, XLA mem fraction, LD_LIBRARY_PATH
```

## Sanity checks
```bash
nvidia-smi                                         # both 1050 Ti visible
python -c "import jax; print(jax.devices())"       # -> [CudaDevice(0), CudaDevice(1)]
python snake_rl.py --diagnose                       # physics check (CPU fine)
python snake_rl.py --smoke                          # ~2 min end-to-end GPU check
```

## Training
```bash
python snake_rl.py --nodes 9 --steps 20000000 --envs 256 --out run9
```

### VRAM tuning (the real constraint on 4 GB)
- `--envs` is the main VRAM driver. Default **256** is sized for a single 4 GB card.
- It must divide `batch_size * num_minibatches = 8192` → valid: 128, 256, 512, 1024, 2048…
- With both GPUs active, `--envs` is split across them (256 → 128/card), so you can go a bit higher.
- If you hit `RESOURCE_EXHAUSTED` / OOM: drop `--envs` (256 → 128) first; then lower
  `XLA_PYTHON_CLIENT_MEM_FRACTION` in `env.sh` if the EGL renderer is competing for VRAM.
- Fewer envs = slower/weaker learning. This hardware trades sample throughput for fitting in 4 GB.

### Multi-GPU
Brax `ppo.train` auto-shards across `jax.local_devices()`, so both cards are used with no code
change. To pin one card (e.g. run two independent experiments, one per GPU):
```bash
CUDA_VISIBLE_DEVICES=0 source env.sh   # terminal 1
CUDA_VISIBLE_DEVICES=1 source env.sh   # terminal 2 (separate tmux window)
```

### CPU fallback
If VRAM is simply too small for a config you need, run MuJoCo on CPU (no MJX): set
`MUJOCO_GL=egl` still works for rendering, but for physics force JAX to CPU with
`JAX_PLATFORMS=cpu` — slower but unlimited memory. The Ryzen 3600 has 12 threads.

## Pinning warning
Do **not** `pip install -U jax`. JAX ≥ 0.6 uses CUDA 13, which dropped Pascal — the GPUs would
vanish from `jax.devices()`. Stay on the pins in `requirements.txt`.
