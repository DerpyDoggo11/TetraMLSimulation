#!/usr/bin/env python3
"""Staged curriculum trainer for ONE robot on ONE GPU. Trains in warm-started stages; each stage
reads the current target-distance frontier from <out>/curriculum.json (advanced by the CPU eval
controller, hifi_eval.py) and continues from the latest checkpoint, so progress accumulates and the
targets get harder over time (anti-fixation). Run via the manager, e.g.:
    CUDA_VISIBLE_DEVICES=0 python train_curriculum.py --nodes 9 --out runs/n9
"""
import argparse
import csv as _csv
import glob
import json
import os
import shutil
import time

import numpy as np

import tetrasnake as T
import traincfg


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _atomic_write(path, obj):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"))
    os.replace(tmp, path)


def body_ext(n):
    P = T.beam_pose(n)
    return float(np.linalg.norm(P - P.mean(0), axis=1).max())


def latest_backup(out):
    """Newest out-of-tree ORBAX backup checkpoint dir for this run, if any (see snake_rl.train save())."""
    run = os.path.basename(os.path.normpath(out)) or "run"
    bdir = os.path.expanduser(os.path.join("~/tetra-checkpoints", run))
    cks = sorted(d for d in glob.glob(os.path.join(bdir, "orbax_*")) if os.path.isdir(d))
    return cks[-1] if cks else None


def last_step(out):
    """Last cumulative env_steps logged in progress.csv (0 if none) — used to resume the step count."""
    try:
        rows = list(_csv.DictReader(open(os.path.join(out, "progress.csv"))))
        return int(float(rows[-1]["env_steps"])) if rows else 0
    except (OSError, ValueError, KeyError, IndexError):
        return 0


def archive_session(out):
    """Before starting a new session, move the previous session's graph + a video + eval into
    sessions/<timestamp>/ so it can be reviewed later. Weights (policy_latest.params) and the
    curriculum frontier are left in place so the new session warm-starts and continues."""
    prog = os.path.join(out, "progress.csv")
    if not os.path.exists(prog):
        return
    steps = reward = 0
    rows = 0
    try:
        with open(prog) as f:
            for r in _csv.DictReader(f):
                rows += 1
                try:
                    steps, reward = int(float(r["env_steps"])), float(r["episode_reward"])
                except (ValueError, KeyError):
                    pass
    except OSError:
        pass
    if rows < 2:                                   # trivial/empty session (e.g. a crash) -> don't archive
        return
    ts = time.strftime("%Y%m%d-%H%M%S")
    sd = os.path.join(out, "sessions", ts)
    os.makedirs(sd, exist_ok=True)
    shutil.move(prog, os.path.join(sd, "progress.csv"))
    for fn in ("eval.json", "curriculum.json", "train_state.json", "meta.json"):
        p = os.path.join(out, fn)
        if os.path.exists(p):
            shutil.copy(p, sd)
    vids = sorted(glob.glob(os.path.join(out, "videos", "vid_*.mp4")))
    if vids:
        shutil.copy(vids[-1], os.path.join(sd, "final.mp4"))
    reach = None
    try:
        reach = json.load(open(os.path.join(sd, "curriculum.json"))).get("reach_max")
    except (OSError, ValueError):
        pass
    _atomic_write(os.path.join(sd, "session.json"),
                  {"ts": ts, "final_steps": steps, "final_reward": round(reward, 2), "rows": rows,
                   "reach_max": reach, "video": vids != [], "archived_at": _now()})
    print(f"archived previous session -> sessions/{ts} ({steps:,} steps, reward {reward:.1f})", flush=True)


def read_frontier(out, ext):
    """Current (reach_min, reach_max) target distances. The CPU controller owns advancement; we
    only create the file on the first stage with the starting (close) frontier."""
    f = os.path.join(out, "curriculum.json")
    try:
        d = json.load(open(f))
        return float(d["reach_min"]), float(d["reach_max"])
    except (OSError, ValueError, KeyError):
        lo, hi = traincfg.CURRICULUM["reach_start"]
        rmin, rmax = ext + lo, ext + hi
        _atomic_write(f, {"reach_min": rmin, "reach_max": rmax, "updated": _now()})
        return rmin, rmax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", type=int, default=9)
    ap.add_argument("--out", required=True)
    ap.add_argument("--envs", type=int, default=traincfg.PPO["num_envs"])
    ap.add_argument("--budget", type=int, default=400_000_000)
    ap.add_argument("--stage-steps", type=int, default=traincfg.CURRICULUM["stage_steps"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    orbax_latest = os.path.join(a.out, "orbax_latest")
    have_ckpt = os.path.isdir(orbax_latest) or latest_backup(a.out) is not None
    resume = last_step(a.out)
    import snake_rl as S                       # imports jax/mujoco (this runs on a GPU)
    ext = body_ext(a.nodes)
    if have_ckpt and resume > 0:               # a restart -> CONTINUE the same session (keep step count + graph)
        total = resume
        print(f"resuming existing session at {total:,} steps", flush=True)
    else:                                      # genuine fresh start -> bank any old data, start a new session
        archive_session(a.out)
        total = 0
    stage = 0
    while total < a.budget:
        rmin, rmax = read_frontier(a.out, ext)
        init = orbax_latest if os.path.isdir(orbax_latest) else latest_backup(a.out)   # warm-start = ORBAX dir
        src = "none" if not init else ("orbax_latest" if init == orbax_latest else os.path.basename(init))
        print(f"[stage {stage}] total {total:,} steps  reach {rmin:.2f}-{rmax:.2f} m  warm-start={src}", flush=True)
        _atomic_write(os.path.join(a.out, "train_state.json"),
                      {"stage": stage, "total_steps": total, "reach_min": rmin, "reach_max": rmax,
                       "body_ext": ext, "updated": _now()})
        S.train(a.nodes, a.stage_steps, a.envs, a.out, init=init, reach=(rmin, rmax),
                step_offset=total, csv_mode=("a" if total > 0 else "w"))
        total += a.stage_steps
        stage += 1


if __name__ == "__main__":
    main()
