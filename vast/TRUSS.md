# Branched truss on vast.ai

Question this run answers: **does a 4-arm truss beat a snake built from the same 12 nodes / 30 actuators?**

| File | Job |
|---|---|
| `truss_sim.py` | robots, fast MJX physics, docking model, tasks (crawl, push, carry) |
| `truss_net.py` | graph policy; same weights fit any robot |
| `truss_train.py` | PPO, resume, per-robot difficulty curriculum, `--check`, `--bench` |
| `truss_eval.py` | re-test in calibrated full-body physics, compare two robots, video |
| `vast/truss.sh` | runs all of it |

## Run
1. Rent 1 GPU with >= 24 GB: RTX 4090 / 3090 / A5000. **Not RTX 50-series**: pinned JAX 0.4.38 predates it.
   Pick >= 16 CPU cores (final test runs on CPU). Image `nvidia/cuda:12.4.1-runtime-ubuntu22.04`, disk 30 GB.
2. On the box, get the code (private repo: use `rsync` from home instead, excluding `.venv .git runs kaggle`):
   ```bash
   git clone https://github.com/DerpyDoggo11/TetraMLSimulation ~/tetra
   ```
3. Set up and run:
   ```bash
   cd ~/tetra && bash vast/setup.sh
   tmux new -s truss
   HOURS=1 TASKS=crawl TAG=crawl bash vast/truss.sh    # cheap first look
   bash vast/truss.sh                                  # full run, at most 6 h training per robot
   ```
   Benchmark prints real steps/s and hours before training starts. Cost = hours x price shown on the listing.
4. Bring results home, then **destroy** the instance:
   ```bash
   rsync -az -e "ssh -p <port>" root@<host>:~/tetra/runs/ runs/
   ```

Knobs: `HOURS` `STEPS` `TASKS` `ROBOTS` `ENVS` `EPISODES` `TAG`. Two GPUs train both robots at once.

## Read the result
`runs/truss-report.txt`. Trust the **full model** column.
- Star clearly wins push/carry -> keep the truss, then grow it:
  `python truss_train.py --robot star-4x2-team2 --init runs/truss-star-4x2/policy_latest.params --out runs/team`
- Star wins nothing -> drop the branched truss.
- Training model high, full model low -> policy exploits simplified physics; do not build.
- Crawl still ~0% after 6 h -> stop and fix reward before spending more.

## Modelled, not proven
- Tips carry a switchable docking connector (3 mm range, lets go near 4 N). Objects must be dockable. No such part exists yet.
- Feet do not roll. Real hubs need fixed rubber feet; `--rolling-feet` shows the effect of getting this wrong.
- Struts passing through each other is penalised, not blocked, in both models; report prints overlap.
- Policy sees exact node and object positions. No camera, battery, wiring or sensor noise.
- One 5 cm cube, 40-120 g, flat floor. No scrubbing, stairs, clutter, or robot-to-robot docking.
