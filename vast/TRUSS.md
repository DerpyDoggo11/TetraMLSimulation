# Branched truss on vast.ai

Question this run answers: **does a 4-arm truss beat a snake built from the same 12 nodes / 30 actuators?**

| File | Job |
|---|---|
| `truss_sim.py` | robots, fast MJX physics, docking model, tasks (crawl, push, carry) |
| `truss_net.py` | graph policy; same weights fit any robot |
| `truss_train.py` | PPO, resume, per-robot difficulty curriculum, `--check`, `--bench` |
| `truss_eval.py` | re-test in calibrated full-body physics, compare two robots, video |
| `geometry_search.py` | compares shapes and actuator strokes without training, on a laptop CPU |
| `vast/truss.sh` | runs all of it |
| `vast/save.sh` | pushes `runs/<TAG>-*` to its own branch; `truss.sh` calls it when it ends, also after a crash |

## Run
1. Rent 1 GPU with >= 24 GB: RTX 4090 / 3090 / A5000. **Not RTX 50-series**: pinned JAX 0.4.38 predates it.
   Pick >= 16 CPU cores (final test runs on CPU). Image `nvidia/cuda:12.4.1-runtime-ubuntu22.04`, disk 30 GB.
2. Once, on your PC (PowerShell): make a key that can only touch this repo. Press Enter twice for no passphrase.
   ```powershell
   ssh-keygen -t ed25519 -f "$HOME\.ssh\tetra_deploy"
   Get-Content "$HOME\.ssh\tetra_deploy.pub"
   ```
   Paste the printed line at GitHub > repo Settings > Deploy keys > Add deploy key, tick **Allow write access**.
3. For each new box, on your PC: send it the key (port and IP from the instance page).
   ```powershell
   scp -P <port> "$HOME\.ssh\tetra_deploy" root@<ip>:/root/.ssh/tetra_deploy
   ```
4. On the box:
   ```bash
   git clone https://github.com/DerpyDoggo11/TetraMLSimulation ~/tetra && cd ~/tetra
   bash vast/save.sh --check        # must print "GitHub push OK"
   bash vast/setup.sh
   tmux new -s truss
   ROBOTS="star-4x1 star-4x2 snake-12" HOURS=3 STEPS=100000000 TAG=shapes bash vast/truss.sh
   ```
   `HOURS` is per robot; one GPU trains them one after the other. Cost = hours x price shown on the listing.
5. It ends with a link. Open it, press **Create pull request**, check the files, then **destroy** the instance.
   No link or `PUSH FAILED`: fetch by hand with `scp -r -P <port> root@<ip>:/root/tetra/runs .` first.

The host of a rented box can read the key. It opens only this repo, but it can write to every branch, so protect `main`
(Settings > Rules) or delete the key on GitHub when you stop renting.

Knobs: `HOURS` `STEPS` `TASKS` `ROBOTS` `ENVS` `EPISODES` `TAG`. Two GPUs train both robots at once.

## Read the result
`runs/<TAG>-report.txt`. Trust the **full model** column.
- Floors vary, so every score is an average over friction 0.3 (wet, dusty) to 1.2 (rubber on clean floor): `GRIP` in
  `truss_sim.py`. The slippery / medium / grippy columns split the full model score; each has a third of the episodes.
- Star clearly wins push/carry -> keep the truss, then grow it:
  `python truss_train.py --robot star-4x2-team2 --init runs/<TAG>-star-4x2/policy_latest.params --out runs/team`
- Policies trained before 2026-12-26 learned on feet that slid and creeped (contact bug): retrain, do not compare.
- Star wins nothing -> drop the branched truss.
- Training model high, full model low -> policy exploits simplified physics; do not build.
- Crawl still ~0% after 6 h -> stop and fix reward before spending more.

## Modelled, not proven
- Tips carry a switchable docking connector (3 mm range, lets go near 4 N). Objects must be dockable. No such part exists yet.
- Feet do not roll. Real hubs need fixed rubber feet; `--rolling-feet` shows the effect of getting this wrong.
- Struts passing through each other is penalised, not blocked, in both models; report prints overlap.
- Policy sees exact node and object positions. No camera, battery, wiring or sensor noise.
- One 5 cm cube, 40-120 g, flat floor. No scrubbing, stairs, clutter, or robot-to-robot docking.
