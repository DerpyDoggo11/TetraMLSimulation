# TetraMLSimulation — run & monitor guide

Set-point DRL for the tetrahelix snake: the robot learns to crawl toward a 3-D target point while
avoiding self-collision. Training runs on **GPU0**, a dashboard publisher renders videos on **GPU1**,
and progress + videos are published to a password-protected **Cloudflare Pages** site.

## 0. One-time setup

**Python env** (only if `.venv` is missing):
```bash
cd ~/Projects/TetraMLSimulation
uv venv --python 3.12
uv pip install -r requirements.txt
```

**Dashboard repo** — already created at https://github.com/DerpyDoggo11/tetra-dashboard
(local clone at `~/tetra-dashboard`, branch `web`). Nothing to do unless it's missing.

**Connect Cloudflare Pages (in the Cloudflare web UI, once):**
1. Cloudflare dashboard → **Workers & Pages → Create → Pages → Connect to Git**.
2. Pick **`DerpyDoggo11/tetra-dashboard`**.
3. **Production branch: `web`** · Framework preset: **None** · Build command: *(empty)* · Output dir: **`/`**.
4. Deploy. Note the `https://<project>.pages.dev` URL.

**Set the dashboard password (Cloudflare, once):**
- Pages project → **Settings → Variables and secrets** → add **`DASH_PASSWORD`** = *your password*
  (optionally `DASH_USER`, default `tetra`) → **Save** → **Retry deployment** / next publish picks it up.
- The site then prompts for user/password on phone or laptop. The password lives only in Cloudflare,
  never in the repo.

## 1. Start training + monitoring

```bash
cd ~/Projects/TetraMLSimulation
./launch.sh
```
This opens one tmux session `tetra`: window `train` (PPO on **GPU0**) + window `pub` (video
publisher on **GPU1**, force-pushes branch `web` every ~5 min → Cloudflare redeploys).

Override any default via env var:
```bash
STEPS=20000000 ENVS=256 TARGET="0.1 0.1 0.02" INTERVAL=300 ./launch.sh
```
- `STEPS` total env steps (default 40M ≈ overnight on one Pascal GPU; ~38k steps/min).
- `TARGET "x y z"` the **demo** target for dashboard videos, as an **offset (metres) from the
  robot's start** — e.g. `0.3 0 0.02` is 30 cm ahead (outside the body). Training itself samples
  random targets 0.20–0.40 m out each episode, so the policy generalizes to any point.
- `ENVS` parallel robots (256 fits 4 GB; must divide 8192).
- `INTERVAL` seconds between published videos.

## 2. Watch it

- **Phone/laptop:** open the `*.pages.dev` URL (enter the password). Charts + fresh videos refresh
  automatically.
- **Terminal:** `tmux attach -t tetra` → `Ctrl-b 0` train, `Ctrl-b 1` publisher, `Ctrl-b d` to detach.
- **GPUs:** `nvtop` — GPU0 (train) and GPU1 (render) should both show activity.

## 3. Stop / restart

```bash
tmux kill-session -t tetra           # stop everything
# restart just the publisher if dashboard videos stall (training keeps running):
tmux send-keys -t tetra:pub C-c
tmux send-keys -t tetra:pub "CUDA_VISIBLE_DEVICES=1 bash -c 'source env.sh; python publish.py --out runs/current --repo ~/tetra-dashboard --nodes 9 --target 0.3 0 0.02 --interval 300'" C-m
```

## 4. Render a one-off video of a saved policy
```bash
source env.sh
CUDA_VISIBLE_DEVICES=1 python snake_rl.py --render runs/current/policy_latest.params --target 0.3 0 0.02 --out /tmp/vids
```

## 5. Tuning (in `snake_rl.py`, top constants)
- `SPEED_W` (100) — main reward: centroid speed toward the target. Raise for a stronger pull.
- `COLLISION_W` (10) — self-intersection penalty. Raise if it still clips through itself; lower if it
  freezes up to avoid any contact.
- `TARGET_MIN/MAX` (0.20/0.40 m) — how far the goal sits from the robot (must stay > body ~0.17 m).
- `REACH_TOL`/`REACH_BONUS` — accuracy bonus when the centroid gets within tolerance.
- `--envs` higher = better/faster learning if VRAM allows (4 GB caps it around 256–512).

Self-collision is a soft capsule/sphere-distance penalty (GPU-cheap), not real MJX contacts; it
discourages phasing but can allow rare slight clipping.
