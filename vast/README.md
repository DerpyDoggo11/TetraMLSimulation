# Running TetraMLSimulation on vast.ai

The local box uses 2× GTX 1050 Ti (Pascal, 4 GB each) — slow, and capped at 256 parallel envs.
A single rented **RTX 4090** (24 GB) is ~10–20× faster and runs **2048 envs**, so PPO converges in
hours instead of days and the gait comes out much cleaner. Cost is ~$0.30–0.50/hr.

## 1. Rent an instance
- On vast.ai pick **1× RTX 4090** (or 3090/A5000 — any ≥24 GB, sm_80+).
- Image: `nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04` (or a PyTorch image — anything with CUDA 12).
- Add a **persistent volume** and mount it at the project dir so checkpoints survive restarts.
- SSH in.

## 2. Get the code + set up (one time)
```bash
git clone <your-repo-url> TetraMLSimulation && cd TetraMLSimulation
bash vast/setup.sh          # installs uv, venv, deps; verifies JAX sees the GPU
```
`setup.sh` prints `jax ... devices: [cuda:0]` — if it doesn't, the image has no CUDA 12, pick another.

## 3. Train
```bash
tmux new -s tetra           # so it keeps running after you disconnect
bash vast/run.sh 9  n9      # 9-node robot
# (open another tmux window for a second run if you rented 2 GPUs:)
#   CUDA_VISIBLE_DEVICES=1 bash vast/run.sh 12 n12
```
Progress streams to `runs/n9/progress.csv` and `runs/n9/train.log`. Detach with `Ctrl-b d`.
It **warm-starts from `runs/n9/orbax_latest`** if present, so you can stop (`Ctrl-c`) and re-run to resume.

## 4. Watch it (optional)
The full dashboard/manager (`server.py`) also runs here — but simplest is to just tail the log, or
scp the latest video down:
```bash
tail -f runs/n9/train.log
# newest rollout video:
ls -t runs/n9/videos/*.mp4 | head
```

## 5. Bring the trained policy home
When reward/closed plateaus, copy the checkpoint back to the local box:
```bash
# from the local machine:
scp -P <port> -r root@<host>:~/TetraMLSimulation/runs/n9/orbax_latest  runs/n9/orbax_latest
scp -P <port>   root@<host>:~/TetraMLSimulation/runs/n9/policy_latest.params runs/n9/
```
Then **destroy the instance** so you stop paying. The local service picks the checkpoint up on its
next restart (it warm-starts from `runs/n9/orbax_latest`).

## What's different from the local setup
- `vast/env-vast.sh` drops the Pascal/NixOS hacks (no `xla_gpu_strict_conv_algorithm_picker`, standard
  driver paths) — real cuDNN convs work on a modern card.
- `TETRA_ENVS` / `TETRA_BATCH` env vars (read by `traincfg.py`) scale the run up; `run.sh` sets 2048.
- Everything else (env, reward shaping, curriculum, checkpoint format) is identical, so a policy trained
  here drops straight back into the local dashboard.
```
