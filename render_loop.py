#!/usr/bin/env python3
"""Render fresh policy videos for every run under --runs-root whenever a checkpoint updates.
Meant to run on CPU (launch.sh sets JAX_PLATFORMS=cpu) so both GPUs stay free for training.
Each run dir has meta.json {name,nodes,target}, policy_latest.params, and gets videos/ written.

    JAX_PLATFORMS=cpu MUJOCO_GL=egl python render_loop.py --runs-root runs --interval 300
"""
import argparse
import glob
import json
import math
import os
import time

_VI = {}          # per-run rotation index, to vary the demo target each render
_NDIR = 6


def varied_offset(rd, run):
    """A goal OFFSET from the start centroid that rotates each render (different direction every
    video), at the run's current curriculum distance — so videos show how it reacts to new goals."""
    try:
        rmax = float(json.load(open(os.path.join(rd, "curriculum.json")))["reach_max"])
    except (OSError, ValueError, KeyError):
        rmax = 0.30
    i = _VI.get(run, 0)
    _VI[run] = i + 1
    ang = 2 * math.pi * (i % _NDIR) / _NDIR
    dz = 0.02 + 0.18 * (i % 3) / 2.0                 # vary elevation too (different angle each video)
    return [round(rmax * math.cos(ang), 3), round(rmax * math.sin(ang), 3), round(dz, 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--interval", type=float, default=300.0)
    ap.add_argument("--seconds", type=float, default=16.0)   # longer demo: show it travel toward the goal
    ap.add_argument("--keep", type=int, default=6)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    import snake_rl as S
    import dashlib
    while True:
        try:
            subs = sorted(d for d in os.listdir(a.runs_root)
                          if os.path.isdir(os.path.join(a.runs_root, d)))
        except OSError:
            subs = []
        for d in subs:
            rd = os.path.join(a.runs_root, d)
            params = os.path.join(rd, "policy_latest.params")
            if not os.path.exists(params):
                continue
            try:
                meta = json.load(open(os.path.join(rd, "meta.json")))
            except (OSError, ValueError):
                meta = {}
            nodes = meta.get("nodes", 9)
            target = varied_offset(rd, d)                # rotate the goal each render (reaction to change)
            vdir = os.path.join(rd, "videos")
            os.makedirs(vdir, exist_ok=True)
            rows = dashlib.read_progress(rd)
            step = rows[-1]["steps"] if rows else 0
            ts = time.strftime("%H%M%S")                 # a fresh timestamped video every cycle
            vid = os.path.join(vdir, f"vid_{step:09d}_{ts}.mp4")
            try:
                S.render(params, vid, nodes, target=target, seconds=a.seconds, height=368, width=640)
                # prune oldest BY MTIME (not name): after a session reset the step number restarts low,
                # so name-sorting would wrongly keep the stale pre-reset videos and delete the new ones
                for old in sorted(glob.glob(os.path.join(vdir, "vid_*.mp4")), key=os.path.getmtime)[:-a.keep]:
                    os.remove(old)
                print(f"[{d}] rendered {vid}", flush=True)
            except Exception as e:
                print(f"[{d}] render failed:", e, flush=True)
        if a.once:
            break
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
