# Branched truss on vast.ai

Question this run answers: **does a 4-arm truss beat a snake built from the same 12 nodes / 30 actuators?**

| File | Job |
|---|---|
| `truss_sim.py` | robots, fast MJX physics, docking model, tasks (crawl, push, carry) |
| `truss_net.py` | graph policy; same weights fit any robot |
| `truss_train.py` | PPO, resume, per-robot difficulty curriculum, `--check`, `--bench` |
| `truss_eval.py` | re-test in calibrated full-body physics, compare two robots, video |
| `vast/truss.sh` | runs all of it |
| `vast/save.sh` | commits `runs/<TAG>-*` and pushes it; `truss.sh` calls it when it ends, also after a crash |

## Run
1. Rent 1 GPU with >= 24 GB: RTX 4090 / 3090 / A5000. **Not RTX 50-series**: pinned JAX 0.4.38 predates it.
   Pick >= 16 CPU cores (final test runs on CPU). Image `nvidia/cuda:12.4.1-runtime-ubuntu22.04`, disk 30 GB.
2. On the box, get the code (private repo: use `rsync` from home instead, excluding `.venv .git runs kaggle`):
   ```bash
   git clone https://github.com/DerpyDoggo11/TetraMLSimulation ~/tetra
   ```
3. Let the box push results (optional, results become as public as the repo):
   ```bash
   ssh-keygen -t ed25519 -f /root/.ssh/github -N "" && cat /root/.ssh/github.pub
   cd ~/tetra
   git remote set-url origin git@github.com:DerpyDoggo11/TetraMLSimulation.git
   git config core.sshCommand "ssh -i /root/.ssh/github -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new"
   ```
   Paste the printed key at GitHub > repo Settings > Deploy keys, with write access. Delete it there after the run.
4. Set up and run:
   ```bash
   cd ~/tetra && bash vast/setup.sh
   tmux new -s truss
   HOURS=1 TASKS=crawl TAG=crawl bash vast/truss.sh    # cheap first look
   bash vast/truss.sh                                  # full run, at most 6 h training per robot
   ```
   Benchmark prints real steps/s and hours before training starts. Cost = hours x price shown on the listing.
5. Without step 3 bring results home by hand. Then check that the files arrived and **destroy** the instance:
   ```bash
   rsync -az -e "ssh -p <port>" root@<host>:~/tetra/runs/ runs/
   ```

Knobs: `HOURS` `STEPS` `TASKS` `ROBOTS` `ENVS` `EPISODES` `TAG`. Two GPUs train both robots at once.

## Read the result
`runs/<TAG>-report.txt`. Trust the **full model** column.
- `progress.csv` averages over floors with 0.5 to 1.4 times normal friction. **slippery** (0.6 times) far above
  **training model** (normal friction) = the policy moves by sliding and gets stuck on a floor with grip.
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
