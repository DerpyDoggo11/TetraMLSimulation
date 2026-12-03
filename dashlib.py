"""Shared helpers for the live dashboard server: progress parsing + robot/training/machine details."""
import csv
import os
import socket
import subprocess

import tetrasnake as T       # plain numpy/scipy module (no jax) -> cheap for the server
import traincfg


def _f(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def robot_info(nodes):
    """Static physical description of an n-node tetrahelix robot."""
    edges = T.chain_edges(nodes)
    return {
        "nodes": nodes,
        "actuators": len(edges),            # lead-screw linear actuators = 3n-6
        "sections": nodes - 3,              # tetrahedral sections
        "topology": "Boerdijk-Coxeter tetrahelix (edges i->i+1,i+2,i+3)",
        "node_spacing_cm": [round(T.L_MIN * 100, 1), round(T.L_MAX * 100, 1)],
        "stroke_mm": round(T.STROKE * 1000, 1),
        "screw_speed_mm_s": round(T.MAX_SPEED * 1000, 1),
        "actuator_force_N": T.F_MAX,
        "dof": 6 + 3 * len(edges) + len(edges),  # body freejoint(6) + ball joints(3/act) + slides(1/act)
    }


def training_info(rows, target_steps, best=None):
    """Live training summary derived from the progress rows."""
    if not rows:
        return {"algo": traincfg.PPO["algo"], "steps": 0, "target_steps": target_steps, "ppo": traincfg.PPO}
    last = rows[-1]
    spm = eta_min = None
    if len(rows) >= 2 and rows[-1]["minutes"] - rows[-2]["minutes"] > 0:
        spm = round((rows[-1]["steps"] - rows[-2]["steps"]) / (rows[-1]["minutes"] - rows[-2]["minutes"]))
        if spm > 0 and target_steps:
            eta_min = round(max(0, target_steps - last["steps"]) / spm)
    if best is None:
        best = max((r["reward"] for r in rows), default=None)
    return {
        "algo": traincfg.PPO["algo"], "ppo": traincfg.PPO,
        "steps": last["steps"], "target_steps": target_steps,
        "pct": round(100 * last["steps"] / target_steps, 1) if target_steps else None,
        "minutes": last["minutes"], "steps_per_min": spm, "eta_min": eta_min,
        "reward": last["reward"], "best_reward": round(best, 2) if best is not None else None,
        "progress_m": last["progress_m"], "collision": last.get("collision"), "speed": last.get("speed"),
    }

_CPU_MODEL = None
_PREV_CPU = None


def read_progress(out):
    rows = []
    p = os.path.join(out, "progress.csv")
    if not os.path.exists(p):
        return rows
    with open(p) as f:
        for row in csv.DictReader(f):
            try:
                rows.append({"steps": int(float(row["env_steps"])), "minutes": float(row["minutes"]),
                             "reward": float(row["episode_reward"]), "progress_m": float(row["progress_m"]),
                             "collision": _f(row.get("collision")), "speed": _f(row.get("speed"))})
            except (ValueError, KeyError):
                pass
    return rows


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
        return sum(v), v[3] + (v[4] if len(v) > 4 else 0)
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


def machine_stats(rows):
    """Live telemetry. CPU% is measured across calls, so call it on a steady cadence."""
    global _PREV_CPU
    cur = _cpu_sample()
    pct = None
    if cur and _PREV_CPU and cur[0] - _PREV_CPU[0] > 0:
        pct = round(100 * (1 - (cur[1] - _PREV_CPU[1]) / (cur[0] - _PREV_CPU[0])), 1)
    _PREV_CPU = cur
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
    return {
        "host": socket.gethostname(), "uptime_h": up_h,
        "cpu": {"model": _cpu_model(), "cores": os.cpu_count(), "pct": pct, "load1": load1},
        "ram": mem, "gpus": gpu_stats(),
        "train": {"steps": rows[-1]["steps"] if rows else 0, "steps_per_min": spm,
                  "reward": rows[-1]["reward"] if rows else None,
                  "progress_m": rows[-1]["progress_m"] if rows else None},
    }
