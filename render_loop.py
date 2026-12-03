#!/usr/bin/env python3
"""Render fresh policy videos for every run under --runs-root whenever a checkpoint updates.
Meant to run on CPU (launch.sh sets JAX_PLATFORMS=cpu) so both GPUs stay free for training.
Each run dir has meta.json {name,nodes,target}, policy_latest.params, and gets videos/ written.

    JAX_PLATFORMS=cpu MUJOCO_GL=egl python render_loop.py --runs-root runs --interval 300
"""
import argparse
import glob
import json
import os
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--interval", type=float, default=300.0)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--keep", type=int, default=6)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    import snake_rl as S
    import dashlib
    seen = {}                                            # run dir -> last checkpoint mtime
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
            mtime = os.path.getmtime(params)
            if seen.get(rd) == mtime:
                continue
            try:
                meta = json.load(open(os.path.join(rd, "meta.json")))
            except (OSError, ValueError):
                meta = {}
            nodes = meta.get("nodes", 9)
            target = meta.get("target")
            vdir = os.path.join(rd, "videos")
            os.makedirs(vdir, exist_ok=True)
            rows = dashlib.read_progress(rd)
            step = rows[-1]["steps"] if rows else 0
            vid = os.path.join(vdir, f"vid_{step:09d}.mp4")
            try:
                S.render(params, vid, nodes, target=target, seconds=a.seconds, height=368, width=640)
                seen[rd] = mtime
                for old in sorted(glob.glob(os.path.join(vdir, "vid_*.mp4")))[:-a.keep]:
                    os.remove(old)
                print(f"[{d}] rendered {vid}", flush=True)
            except Exception as e:
                print(f"[{d}] render failed:", e, flush=True)
        if a.once:
            break
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
