#!/usr/bin/env python3
"""Render a fresh policy video into the videos dir whenever the checkpoint updates (GPU1).
No git, no JSON — the live server (server.py) serves the dir. Run:
    CUDA_VISIBLE_DEVICES=1 python render_loop.py --out runs/current --videos runs/current/videos \
        --nodes 9 --target 0.3 0 0.02 --interval 300
"""
import argparse
import glob
import os
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="training dir with policy_latest.params")
    ap.add_argument("--videos", required=True, help="dir to write mp4s into")
    ap.add_argument("--nodes", type=int, default=9)
    ap.add_argument("--target", type=float, nargs=3, default=None, help="offset from start centroid")
    ap.add_argument("--interval", type=float, default=300.0)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--keep", type=int, default=6)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.videos, exist_ok=True)
    import snake_rl as S
    import dashlib
    params = os.path.join(a.out, "policy_latest.params")
    last_mtime = None
    while True:
        if os.path.exists(params):
            mtime = os.path.getmtime(params)
            if mtime != last_mtime:
                rows = dashlib.read_progress(a.out)
                step = rows[-1]["steps"] if rows else 0
                vid = os.path.join(a.videos, f"vid_{step:09d}.mp4")
                try:
                    S.render(params, vid, a.nodes, target=a.target, seconds=a.seconds, height=368, width=640)
                    last_mtime = mtime
                    for old in sorted(glob.glob(os.path.join(a.videos, "vid_*.mp4")))[:-a.keep]:
                        os.remove(old)
                    print(f"rendered {vid}", flush=True)
                except Exception as e:
                    print("render failed:", e, flush=True)
        if a.once:
            break
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
