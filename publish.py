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


_CPU_MODEL = None


def _cpu_model():
    global _CPU_MODEL
    if _CPU_MODEL is None:
        _CPU_MODEL = "cpu"
        try:
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    _CPU_MODEL = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
    return _CPU_MODEL


def _cpu_sample():
    try:
        v = [int(x) for x in open("/proc/stat").readline().split()[1:]]
        return sum(v), v[3] + (v[4] if len(v) > 4 else 0)   # (total, idle)
    except (OSError, ValueError):
        return None


def _num(s):
    try:
        return float(s.strip())
    except ValueError:
        return None


def gpu_stats():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,"
             "temperature.gpu,power.draw,power.limit", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return []
    gpus = []
    for line in out.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) >= 8:
            gpus.append({"i": int(_num(f[0]) or 0), "name": f[1].replace("NVIDIA ", ""),
                         "util": _num(f[2]), "mem_used": _num(f[3]), "mem_total": _num(f[4]),
                         "temp": _num(f[5]), "power": round(_num(f[6]) or 0),
                         "power_max": round(_num(f[7]) or 0)})
    return gpus


def machine_stats(rows, prev_cpu):
    """Live machine telemetry for the dashboard. Returns (stats_dict, cpu_sample_for_next_call)."""
    import socket
    cur = _cpu_sample()
    pct = None
    if cur and prev_cpu and cur[0] - prev_cpu[0] > 0:
        pct = round(100 * (1 - (cur[1] - prev_cpu[1]) / (cur[0] - prev_cpu[0])), 1)
    mem = {}
    try:
        d = {}
        for line in open("/proc/meminfo"):
            k, v = line.split(":")
            d[k] = int(v.split()[0])
        tot = d["MemTotal"] / 1048576
        avail = d.get("MemAvailable", d.get("MemFree", 0)) / 1048576
        mem = {"used_gb": round(tot - avail, 1), "total_gb": round(tot, 1)}
    except (OSError, KeyError):
        pass
    try:
        load1 = round(float(open("/proc/loadavg").read().split()[0]), 2)
    except (OSError, ValueError):
        load1 = None
    try:
        up_h = round(float(open("/proc/uptime").read().split()[0]) / 3600, 1)
    except (OSError, ValueError):
        up_h = None
    spm = None
    if len(rows) >= 2 and rows[-1]["minutes"] - rows[-2]["minutes"] > 0:
        spm = round((rows[-1]["steps"] - rows[-2]["steps"]) / (rows[-1]["minutes"] - rows[-2]["minutes"]))
    stats = {
        "host": socket.gethostname(), "uptime_h": up_h,
        "cpu": {"model": _cpu_model(), "cores": os.cpu_count(), "pct": pct, "load1": load1},
        "ram": mem, "gpus": gpu_stats(),
        "train": {"steps": rows[-1]["steps"] if rows else 0,
                  "steps_per_min": spm,
                  "reward": rows[-1]["reward"] if rows else None,
                  "progress_m": rows[-1]["progress_m"] if rows else None},
    }
    return stats, cur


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

    last_render, last_mtime, prev_cpu = 0.0, None, None
    params = os.path.join(a.out, "policy_latest.params")
    while True:
        rows = read_progress(a.out)
        machine, prev_cpu = machine_stats(rows, prev_cpu)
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
                   "latest": rows[-1] if rows else None, "history": rows, "machine": machine},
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
