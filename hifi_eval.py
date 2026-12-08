#!/usr/bin/env python3
"""CPU high-fidelity evaluation + curriculum controller (the CPU's job). Periodically, for each run:
load the latest checkpoint, roll the deterministic policy out in an ACCURATE physics sim (more Newton
iterations than the cheap training sim) toward several targets at the current frontier distance, and
measure how many it actually reaches. Writes <out>/eval.json for the dashboard, and when the policy
passes (>= success_frac reached) it EXTENDS the frontier in <out>/curriculum.json so the GPU trainer
gets harder targets next stage. This both validates (catches cheap-solver exploits) and drives the
curriculum. Runs on CPU (manager sets JAX_PLATFORMS=cpu + taskset + nice).
"""
import argparse
import json
import math
import os
import time

import numpy as np

import tetrasnake as T
import traincfg

C = traincfg.CURRICULUM


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _atomic_write(path, obj):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"))
    os.replace(tmp, path)


def body_ext(n):
    P = T.beam_pose(n)
    return float(np.linalg.norm(P - P.mean(0), axis=1).max())


def eval_policy(S, jax, jp, nodes, ckpt, rmax, n_targets, seconds, iters):
    """Final centroid->target distance for n_targets directions at distance rmax, high-fidelity."""
    env = S.SnakeCrawl(nodes)
    env.mj.opt.iterations = iters                    # more accurate contact solve than training (x4)
    env.sys = S.mjx.put_model(env.mj)
    params = S.adapt_params(S.brax_model.load_params(ckpt), env.observation_size)
    nets = S.make_networks(env.observation_size, env.action_size)
    policy = jax.jit(S.ppo_networks.make_inference_fn(nets)(params, deterministic=True))
    step = jax.jit(env.step)
    reset_to = jax.jit(env.reset_to)
    start_c = np.asarray(env._start_c)
    nsteps = int(seconds / S.CTRL_DT)
    key = jax.random.PRNGKey(0)
    dists = []
    for i in range(n_targets):
        ang = 2 * math.pi * i / n_targets
        target = start_c + np.array([rmax * math.cos(ang), rmax * math.sin(ang), 0.02])
        st = reset_to(key, jp.asarray(target))
        k = key
        for _ in range(nsteps):
            k, sub = jax.random.split(k)
            st = step(st, policy(st.obs, sub)[0])
        final = np.asarray(st.pipeline_state.xpos[env._nodes]).mean(0)
        dists.append(float(np.linalg.norm(final - target)))
    return dists


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--interval", type=float, default=300.0)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    import jax
    import jax.numpy as jp
    import snake_rl as S
    while True:
        try:
            subs = sorted(d for d in os.listdir(a.runs_root) if os.path.isdir(os.path.join(a.runs_root, d)))
        except OSError:
            subs = []
        for d in subs:
            rd = os.path.join(a.runs_root, d)
            ckpt = os.path.join(rd, "policy_latest.params")
            cur = os.path.join(rd, "curriculum.json")
            if not (os.path.exists(ckpt) and os.path.exists(cur)):
                continue
            try:
                meta = json.load(open(os.path.join(rd, "meta.json")))
                nodes = int(meta.get("nodes", 9))
                frontier = json.load(open(cur))
                rmin, rmax = float(frontier["reach_min"]), float(frontier["reach_max"])
                dists = eval_policy(S, jax, jp, nodes, ckpt, rmax,
                                    C["eval_targets"], C["eval_seconds"], C["hifi_iterations"])
                # the robot starts ~rmax from each target; "passed" = it closed at least min_closed toward it
                closed = [rmax - d for d in dists]
                succ = float(np.mean([c >= C["min_closed"] for c in closed]))
                _atomic_write(os.path.join(rd, "eval.json"),
                              {"success_frac": succ, "mean_dist_m": float(np.mean(dists)),
                               "mean_closed_m": float(np.mean(closed)), "reach_max": rmax,
                               "targets": len(dists), "fidelity": f"Newton x{C['hifi_iterations']}",
                               "updated": _now()})
                ext = body_ext(nodes)
                cap = ext + C["reach_cap"]
                if succ >= C["success_frac"] and rmax < cap:
                    new_rmax = min(cap, rmax + C["reach_step"])
                    _atomic_write(cur, {"reach_min": rmin, "reach_max": new_rmax, "updated": _now()})
                    print(f"[{d}] success {succ:.0%} -> frontier {rmax:.2f}->{new_rmax:.2f} m", flush=True)
                else:
                    print(f"[{d}] success {succ:.0%} (frontier {rmax:.2f} m, mean {np.mean(dists):.3f} m)", flush=True)
            except Exception as e:
                print(f"[{d}] eval failed:", e, flush=True)
        if a.once:
            break
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
