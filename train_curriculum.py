#!/usr/bin/env python3
"""Staged curriculum trainer for ONE robot on ONE GPU. Trains in warm-started stages; each stage
reads the current target-distance frontier from <out>/curriculum.json (advanced by the CPU eval
controller, hifi_eval.py) and continues from the latest checkpoint, so progress accumulates and the
targets get harder over time (anti-fixation). Run via the manager, e.g.:
    CUDA_VISIBLE_DEVICES=0 python train_curriculum.py --nodes 9 --out runs/n9
"""
import argparse
import json
import os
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
    import snake_rl as S                       # imports jax/mujoco (this runs on a GPU)
    ext = body_ext(a.nodes)
    total, stage = 0, 0
    while total < a.budget:
        rmin, rmax = read_frontier(a.out, ext)
        ckpt = os.path.join(a.out, "policy_latest.params")
        init = ckpt if os.path.exists(ckpt) else None
        print(f"[stage {stage}] total {total:,} steps  reach {rmin:.2f}-{rmax:.2f} m  "
              f"warm-start={'yes' if init else 'no'}", flush=True)
        _atomic_write(os.path.join(a.out, "train_state.json"),
                      {"stage": stage, "total_steps": total, "reach_min": rmin, "reach_max": rmax,
                       "body_ext": ext, "updated": _now()})
        S.train(a.nodes, a.stage_steps, a.envs, a.out, init=init, reach=(rmin, rmax),
                step_offset=total, csv_mode=("a" if total > 0 else "w"))
        total += a.stage_steps
        stage += 1


if __name__ == "__main__":
    main()
