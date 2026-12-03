#!/usr/bin/env python3
"""Dashboard publisher: render policy videos (on GPU1) + build progress.json, then force-push a
single-commit `web` branch to the Cloudflare-Pages-connected repo so videos never bloat history.

Run (GPU1, while training runs on GPU0):
    CUDA_VISIBLE_DEVICES=1 python publish.py --out runs/current --repo ~/tetra-dashboard \
        --nodes 9 --target 0.12 0 0 --interval 300
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import time


def read_progress(out):
    rows = []
    p = os.path.join(out, "progress.csv")
    if not os.path.exists(p):
        return rows
    with open(p) as f:
        for row in csv.DictReader(f):
            try:
                rows.append({
                    "steps": int(float(row["env_steps"])),
                    "minutes": float(row["minutes"]),
                    "reward": float(row["episode_reward"]),
                    "progress_m": float(row["progress_m"]),
                })
            except (ValueError, KeyError):
                pass
    return rows


def git_publish(repo, msg):
    """One root commit on branch `web`, force-pushed -> no history growth from videos."""
    def git(*a):
        subprocess.run(["git", "-C", repo, *a], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    git("checkout", "--orphan", "_pub")
    git("add", "-A")
    git("-c", "user.email=bot@tetra.local", "-c", "user.name=tetra-bot", "commit", "-m", msg)
    git("branch", "-M", "web")
    git("push", "-f", "origin", "web")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="training dir with policy_latest.params + progress.csv")
    ap.add_argument("--repo", required=True, help="dashboard git repo (CF Pages branch `web`)")
    ap.add_argument("--nodes", type=int, default=9)
    ap.add_argument("--target", type=float, nargs=3, default=None, help="demo target point for videos")
    ap.add_argument("--interval", type=float, default=300.0, help="min seconds between rendered videos")
    ap.add_argument("--refresh", type=float, default=30.0, help="seconds between progress/json pushes")
    ap.add_argument("--seconds", type=float, default=8.0, help="video length")
    ap.add_argument("--keep", type=int, default=6, help="how many recent videos to retain")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()

    repo = os.path.expanduser(a.repo)
    vdir = os.path.join(repo, "videos")
    os.makedirs(vdir, exist_ok=True)
    import snake_rl as S           # imported here so --help is instant and GPU init is lazy

    last_render, last_mtime = 0.0, None
    params = os.path.join(a.out, "policy_latest.params")
    while True:
        rows = read_progress(a.out)
        did_video = False
        if os.path.exists(params):
            mtime = os.path.getmtime(params)
            if time.time() - last_render >= a.interval and mtime != last_mtime:
                step = rows[-1]["steps"] if rows else 0
                vid = os.path.join(vdir, f"vid_{step:09d}.mp4")
                try:
                    S.render(params, vid, a.nodes, target=a.target, seconds=a.seconds, height=368, width=640)
                    last_render, last_mtime, did_video = time.time(), mtime, True
                    for old in sorted(glob.glob(os.path.join(vdir, "vid_*.mp4")))[:-a.keep]:
                        os.remove(old)
                except Exception as e:                       # keep the loop alive on a bad checkpoint
                    print("render failed:", e, flush=True)

        vids = sorted(glob.glob(os.path.join(vdir, "vid_*.mp4")), reverse=True)
        json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "nodes": a.nodes, "target": a.target,
                   "latest": rows[-1] if rows else None, "history": rows},
                  open(os.path.join(repo, "progress.json"), "w"))
        json.dump([os.path.relpath(v, repo) for v in vids],
                  open(os.path.join(repo, "videos.json"), "w"))
        try:
            git_publish(repo, f"pub {time.strftime('%H:%M:%S')}{' +video' if did_video else ''}")
            print(f"published  videos={len(vids)}  new_video={did_video}  "
                  f"step={rows[-1]['steps'] if rows else 0}", flush=True)
        except subprocess.CalledProcessError as e:
            print("git publish failed:", e, flush=True)
        if a.once:
            break
        time.sleep(a.refresh)


if __name__ == "__main__":
    main()
