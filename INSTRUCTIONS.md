# TetraMLSimulation — run & monitor guide

Set-point DRL for the tetrahelix snake: it learns to crawl toward a 3-D target while avoiding
self-collision. A **manager service** runs on boot and drives four jobs: **9-node curriculum
training on GPU0**, **12-node on GPU1**, **CPU high-fidelity eval + curriculum controller**, and
**CPU video rendering** — then serves a **live, password-protected dashboard** at a **stable
Tailscale Funnel URL**. You control everything (Start / Stop / Restart) from the website.

**Curriculum (anti-fixation):** each GPU trains in warm-started stages starting with *close*
targets, and the CPU periodically re-simulates the latest policy at higher physics fidelity
(Newton x20) to measure how far it can actually reach; when it succeeds, the CPU **extends the
target frontier** so the robot must keep finding new locomotion instead of fixating on stretching.
The entropy bonus is also raised for more exploration. Tune it in `traincfg.py` (`CURRICULUM`,
`entropy_cost`).

## 0. One-time setup

**Python env** (if `.venv` is missing):
```bash
cd ~/Projects/TetraMLSimulation && uv venv --python 3.12 && uv pip install -r requirements.txt
```

**Dashboard password** (fail-closed — the dashboard is locked until this exists):
```bash
echo 'DASH_PASSWORD=pick-a-password' | sudo tee /etc/tetra.env && sudo chmod 600 /etc/tetra.env
```

**Enable Tailscale Funnel** (one-time, in the Tailscale admin console → https://login.tailscale.com):
- Access controls: make sure Funnel is allowed for this node (add the `funnel` node attribute), and
- enable **MagicDNS + HTTPS certificates** (Settings → DNS). Your stable URL will be
  `https://nixos.<your-tailnet>.ts.net`.

**Install the services + apply:**
```bash
sudo cp ~/config-tetra.nix /etc/nixos/configuration.nix && sudo nixos-rebuild switch
```
(That's your live config plus two systemd services: `tetra` = the manager, `tetra-funnel` = the
public URL. No reboot needed.) Training **auto-starts on boot** from here on.

## 1. Use it — just open the URL

Open **`https://nixos.<your-tailnet>.ts.net`** on your phone or laptop, pick **Tetra ML** and enter the password
(username ignored). You get:
- **Machine panel:** both GPUs (util / VRAM / temp / power), CPU %/model/load, RAM, uptime.
- **Per-run cards:** robot details (nodes, actuators, sections, stroke, node gap, screw speed, DOF,
  force), live training (steps / target / %, steps-min, ETA, elapsed, reward, best, distance closed,
  collision, speed), the PPO config, the reward/distance chart, and the latest rollout videos.
- **Buttons:** Start / Stop / Restart — for all jobs (header) or per run (each card). Fully remote.

The two trainings auto-start on boot; use the buttons to stop/restart or start a fresh run anytime.

The same address also hosts the Create: Astral modpack panel at `/astral/` (own password, own process,
repo `create-astral-server`); `server.py` only proxies it to `127.0.0.1:8788`.

## 2. Terminal management (optional)
```bash
systemctl status tetra tetra-funnel        # service state
journalctl -u tetra -f                      # manager log (job start/stop)
tail -f runs/train9.log runs/train12.log runs/render.log   # training/render output
sudo systemctl restart tetra                # restart the whole manager (and its jobs)
tailscale funnel status                     # confirm the public URL is live
```

## 3. Change robot sizes / steps / envs
Edit the `ExecStart` line (`--nodes0 9 --nodes1 12 --steps … --envs …`) in
`/etc/nixos/configuration.nix` and `sudo nixos-rebuild switch`. Or, for a one-off without the
service: `export DASH_PASSWORD=… ; NODES0=9 NODES1=9 STEPS=20000000 ./launch.sh` (Ctrl-C stops it).

## 4. Tuning (top of `snake_rl.py`)
- `SPEED_W` (100) — main reward: centroid speed toward the target.
- `COLLISION_W` (10) — self-intersection penalty; raise if it still clips through itself.
- `REACH_TOL`/`REACH_BONUS` — accuracy bonus near the target.
- PPO hyperparameters live in `traincfg.py` (shown on the dashboard).
- Target distance auto-sizes per robot (`body_ext + 0.04..0.24` in `SnakeCrawl.__init__`), always
  outside the body for any node count.

## Notes
- The Funnel URL is **stable** (your `ts.net` hostname) and the password gates it (fail-closed: no
  `/etc/tetra.env` ⇒ nobody gets in).
- Self-collision is a soft capsule/sphere-distance penalty, not real MJX contacts; rare slight
  clipping is possible. A good crawl-to-target needs millions of steps — watch the dashboard.
- One training run per GPU is a hardware limit (Brax multi-GPU MJX crashes on Pascal); hence two
  robots in parallel.
