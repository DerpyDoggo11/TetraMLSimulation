# TetraMLSimulation — run & monitor guide

Set-point DRL for the tetrahelix snake: it learns to crawl toward a 3-D target point while avoiding
self-collision. Training runs on **GPU0**, a renderer makes videos on **GPU1**, and a tiny local
server exposes a **live, password-protected dashboard** through a **Cloudflare Tunnel** — viewable on
your phone or laptop with real-time machine telemetry (GPU/CPU/RAM/throughput), charts, and videos.

## 0. One-time setup

**Python env** (only if `.venv` is missing):
```bash
cd ~/Projects/TetraMLSimulation
uv venv --python 3.12
uv pip install -r requirements.txt
```

**Install cloudflared** (adds it to the system, no reboot):
```bash
sudo cp ~/config-cf.nix /etc/nixos/configuration.nix && sudo nixos-rebuild switch
```
(That file is your live config plus one line: `cloudflared` in `systemPackages`.)

## 1. Start training + the live dashboard

```bash
cd ~/Projects/TetraMLSimulation
export DASH_PASSWORD='pick-a-password'     # required; this gates the dashboard
./launch.sh
```
This opens a tmux session `tetra` with four windows that **max out both GPUs**: `train9`
(9-node robot on **GPU0**), `train12` (12-node on **GPU1**), `render` (videos on the **CPU**, so
neither GPU is stolen), and `serve` (local server + Cloudflare quick-tunnel). Each robot is a
separate run under `runs/` — one training run can't span both GPUs on this Pascal hardware (Brax's
multi-GPU MJX crashes with a BLAS/cuSolver error), so we train two sizes in parallel instead.

**Get your URL:** `tmux attach -t tetra` → `Ctrl-b 3` (serve window) → look for
`https://<random>.trycloudflare.com`. Open it on your phone, enter the password (username is
ignored — leave it blank or type anything). The dashboard shows a card per run plus a live machine
panel (both GPUs' util/VRAM/temp/power, CPU, RAM, throughput). Detach with `Ctrl-b d`;
windows are `Ctrl-b 0/1/2/3` = train9 / train12 / render / serve.

Override defaults via env, e.g.:
```bash
NODES0=9 NODES1=12 STEPS=60000000 ENVS=256 INTERVAL=300 ./launch.sh
```
- `NODES0`/`NODES1` the two robot sizes (GPU0 / GPU1). Set them equal (e.g. `NODES0=9 NODES1=9`)
  to train two seeds of the same task instead.
- `STEPS` total env steps per run (default 40M ≈ overnight on one Pascal GPU; ~38k steps/min).
- `INTERVAL` seconds between rendered videos. `PORT` local server port (default 8787).
- Targets are sized per robot automatically (just outside each body); demo-video targets live in
  each `runs/n*/meta.json`.

## 2. Watch / stop

- **Phone/laptop:** the `trycloudflare.com` URL. Charts + machine panel refresh every ~15 s; new
  videos appear as they render. Everything is served live from the box (no build quotas).
- **Terminal:** `tmux attach -t tetra` → `Ctrl-b 0/1/2/3` = train9 / train12 / render / serve · `Ctrl-b d`.
- **GPUs:** `nvtop` — both GPU0 and GPU1 should be ~100% (one training run each).
- **Stop everything:** `tmux kill-session -t tetra`.

## 3. Permanent URL (optional — the quick tunnel URL changes each launch)

The default quick tunnel needs no account but gives a new random URL each run. For a stable URL you
need a domain on Cloudflare:
```bash
cloudflared tunnel login                        # authorize + pick your CF domain
cloudflared tunnel create tetra                 # creates a tunnel + credentials
cloudflared tunnel route dns tetra tetra.yourdomain.com
cloudflared tunnel run --url http://localhost:8787 tetra
```
Then replace the `cloudflared tunnel --url …` line in `launch.sh` with `cloudflared tunnel run … tetra`.

## 4. Tuning (top of `snake_rl.py`)
- `SPEED_W` (100) — main reward: centroid speed toward the target. Raise for a stronger pull.
- `COLLISION_W` (10) — self-intersection penalty. Raise if it still clips through itself.
- target distance is auto-sized per robot (`body_ext + 0.04..0.24` in `SnakeCrawl.__init__`), so the
  goal always spawns just outside the body for any node count.
- `REACH_TOL`/`REACH_BONUS` — accuracy bonus when the centroid gets within tolerance.
- `--envs` higher = better/faster learning if VRAM allows (4 GB caps it ~256–512).

## Notes
- Self-collision is a soft capsule/sphere-distance penalty (GPU-cheap), not real MJX contacts; it
  discourages phasing but can allow rare slight clipping.
- A real policy needs millions of steps before the crawl-to-target looks good; watch the dashboard.
- Alternative transport: `publish.py` still implements the git-connected Cloudflare **Pages**
  publisher (force-pushes the `tetra-dashboard` repo). It's limited to ~500 builds/month, so it's
  only for infrequent updates — the tunnel path above is what gives live data.
