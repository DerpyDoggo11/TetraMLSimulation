#!/usr/bin/env python3
"""Compare truss shapes (star arms x segments, snakes) and actuator strokes WITHOUT training a policy.

Every design is driven into random and curled poses in the full-body model until it rests on the floor. In each
resting pose it is loaded until it gives way (measured in simulation, not calculated):
  high_cm     90th percentile height of the highest free arm tip
  out_cm      90th percentile distance of a free tip beyond the feet
  lift_g      median load on the highest free tip before it drops 1 cm (tested up to 500 g)
  push_N      median sideways force on it before it gives way 1 cm (up to 5 N, floor friction 0.75)
  speed_mm_s  median speed of the centre of mass over three planted feet (upper bound for
              walking, from a linear program on the strut speeds)
  free        share of poses with a free tip
  motor_N     90th percentile of the motor force needed to hold 100 g on that tip, where it holds
What it cannot tell: whether a policy LEARNS to use the shape. Train the best two or three to find out.

    python geometry_search.py                                    # ~10 min on 8 cores -> runs/morphology/geometry.csv
    python geometry_search.py --shapes star-4x2 --strokes 55 --poses 10 --force 40
"""
import argparse
import csv
import itertools
import multiprocessing as mp
import os

import numpy as np

SHAPES = ["snake-8", "snake-12", "snake-16", "star-3x2", "star-3x3", "star-4x1", "star-4x2", "star-4x3"]
G, MU = 9.81, 0.75


def set_stroke(T, s):
    """A longer stroke needs a longer screw AND a longer nut tube, so the retracted length grows too."""
    T.STROKE = T.SCREW_LEN = s
    T.TUBE_LEN = s + 0.005
    T.L_MIN = T.SCREW_START + T.TUBE_LEN + 0.0085
    T.L_MAX = T.L_MIN + s


def rigidity(P, E):
    """(struts, 3n): strut length rate = R @ node velocities. Node forces of strut compressions f = R.T @ f."""
    R = np.zeros((len(E), 3 * len(P)))
    for k, (i, j) in enumerate(E):
        u = (P[j] - P[i]) / np.linalg.norm(P[j] - P[i])
        R[k, 3 * i:3 * i + 3], R[k, 3 * j:3 * j + 3] = -u, u
    return R


def pull(m, d, node, axis, sign, top, dt):
    """Ramp a force on `node` to `top` N in 3 s. Returns (force when the node gave way 1 cm, peak motor force at 1 N)."""
    import mujoco
    e, steps = mujoco.MjData(m), int(3 / dt)
    e.qpos[:], e.ctrl[:] = d.qpos, d.ctrl
    mujoco.mj_forward(m, e)
    start, motor = e.xpos[node].copy(), np.nan
    for k in range(steps):
        x = top * k / steps
        e.xfrc_applied[node, :3] = x * sign * np.asarray(axis)
        mujoco.mj_step(m, e)
        if x <= 1:
            motor = np.abs(e.actuator_force).max()
        if (e.xpos[node] - start) @ axis * sign > 0.01:
            return x, motor if x > 1 else np.nan
    return top, motor


def body_speed(P, E, W, feet, vmax):
    """Mean over 4 directions of the best centre-of-mass speed with 3 feet planted (other contacts may lift)."""
    from scipy.optimize import linprog
    n, R, com = len(P), rigidity(P, E), (P * W[:, None]).sum(0)[:2] / W.sum()

    def inside(t):
        a, b, c = P[list(t), :2]
        d = [np.cross(q - p, com - p) for p, q in ((a, b), (b, c), (c, a))]
        return min(d) > 0 or max(d) < 0
    tri = [t for t in itertools.combinations(feet, 3) if inside(t)][:12]
    best = np.zeros(4)
    for t in tri:
        bounds = [(0, 0) if i // 3 in t else (0, None) if i // 3 in feet and i % 3 == 2 else (None, None) for i in range(3 * n)]
        for k, (x, y) in enumerate(((1, 0), (0, 1), (-1, 0), (0, -1))):
            c = np.zeros(3 * n)
            c[0::3], c[1::3] = -x * W / W.sum(), -y * W / W.sum()
            s = linprog(c, np.vstack([R, -R]), np.full(2 * len(E), vmax), bounds=bounds, method="highs")
            if s.status == 0:
                best[k] = max(best[k], -s.fun)
    return best.mean() if tri else np.nan


def rest(m, d, ids, start, goal, dt):
    """Drive the struts to `goal`, then wait until the robot lies still. False = still moving after 5 s."""
    import mujoco
    steps = int(0.8 / dt)
    for k in range(steps):
        d.ctrl[:] = start + (goal - start) * k / steps
        mujoco.mj_step(m, d)
    d.ctrl[:] = goal
    for _ in range(20):
        old = d.xpos[ids].copy()
        mujoco.mj_step(m, d, int(0.25 / dt))
        if np.abs(d.xpos[ids] - old).max() < 0.0003:
            return True
    return False


def design(job):
    spec, stroke, poses, force, seed = job
    import mujoco

    import tetrasnake as T
    set_stroke(T, stroke)
    import truss_eval as E
    import truss_sim as S
    r = S.make_robot(spec)
    size = (T.L_MIN + T.L_MAX) / 2 / np.linalg.norm(r.P0[r.edges[:, 1]] - r.P0[r.edges[:, 0]], axis=1).mean()
    r.P0 = r.P0 * size
    r.P0[:, 2] += T.NODE_R - r.P0[:, 2].min()
    L0 = np.linalg.norm(r.P0[r.edges[:, 1]] - r.P0[r.edges[:, 0]], axis=1)
    assert (L0 > T.L_MIN).all() and (L0 < T.L_MAX).all(), f"{spec}: rest shape outside the stroke"
    m = mujoco.MjModel.from_xml_string(E.full_xml(r, r.P0, S))
    m.geom_friction[:, 0] *= MU / 1.2
    m.actuator_forcerange[:] = [-force, force]
    ids = [m.body(f"n{i}").id for i in range(r.n)]
    W, rng, out = S.node_masses(r, r.P0), np.random.default_rng(seed), []
    mid = (r.P0[r.edges[:, 0]] + r.P0[r.edges[:, 1]]) / 2 - r.P0.mean(0)
    mid /= np.linalg.norm(mid, axis=1).max()
    for p in range(poses):
        d = mujoco.MjData(m)
        goal = rng.uniform(0, 1, len(L0))
        if p % 2:                                        # curl: struts on one side long, on the other short
            u = rng.normal(size=3)
            goal = np.clip(0.5 + 1.2 * mid @ (u / np.linalg.norm(u)) + rng.normal(0, 0.2, len(L0)), 0, 1)
        still = rest(m, d, ids, L0 - T.L_MIN, goal * stroke, E.DT)
        P = d.xpos[ids].copy()
        if not still or not np.isfinite(P).all():
            continue
        feet = [i for i in range(r.n) if P[i, 2] < T.NODE_R + 0.0003]
        row = dict.fromkeys(("high", "out", "lift", "push", "need"), np.nan)
        row["speed"] = 1000 * body_speed(P, r.edges, W, feet, T.MAX_SPEED) if len(feet) > 2 else np.nan
        free = [t for t in r.tips if P[t, 2] > 0.04]
        row["free"] = bool(free)
        if free and len(feet) > 2:
            t = max(free, key=lambda i: P[i, 2])
            c = P[feet, :2].mean(0)
            away = P[t, :2] - c
            far = np.linalg.norm(away)
            away = away / max(far, 1e-6)
            row["high"] = 100 * P[t, 2]
            row["out"] = 100 * max((P[i, :2] - c) @ v - ((P[feet, :2] - c) @ v).max()
                                   for i in free for v in [(P[i, :2] - c) / max(np.linalg.norm(P[i, :2] - c), 1e-6)])
            x, row["need"] = pull(m, d, ids[t], (0, 0, 1), -1, 5.0, E.DT)
            row["lift"] = 1000 * x / G
            row["push"] = pull(m, d, ids[t], (away[0], away[1], 0), -1, 5.0, E.DT)[0]
        out.append(row)
    q = lambda k, p: round(float(np.nanpercentile([x[k] for x in out], p)), 1) if any(np.isfinite(x[k]) for x in out) else float("nan")
    avg = lambda k: round(float(np.nanmean([x[k] for x in out])), 2) if any(np.isfinite(x[k]) for x in out) else float("nan")
    n_act = len(r.edges)
    return dict(shape=spec, stroke_mm=round(1000 * stroke), actuators=n_act, usd=round(6 * n_act + 1.5 * r.n + 20 * max(0, stroke - 0.055) * n_act),
                weight_g=round(1000 * W.sum()), high_cm=q("high", 90), out_cm=q("out", 90), lift_g=q("lift", 50),
                push_N=q("push", 50), speed_mm_s=q("speed", 50), free=avg("free"), motor_N=q("need", 90),
                poses=len(out))


def show(rows):
    keys = list(rows[0])
    print("  ".join(k.rjust(max(len(k), 6)) if k != "shape" else k.ljust(9) for k in keys))
    for r in rows:
        print("  ".join(str(r[k]).rjust(max(len(k), 6)) if k != "shape" else r[k].ljust(9) for k in keys), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="+", default=SHAPES)
    ap.add_argument("--strokes", type=float, nargs="+", default=[40, 55, 70, 85], help="mm")
    ap.add_argument("--poses", type=int, default=40)
    ap.add_argument("--force", type=float, default=40.0, help="motor stall force, N")
    ap.add_argument("--workers", type=int, default=min(8, max(1, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", default="runs/morphology/geometry.csv")
    a = ap.parse_args()
    os.environ.update(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NPROC="2")
    jobs = [(s, k / 1000, a.poses, a.force, 0) for s in a.shapes for k in a.strokes]
    with mp.get_context("spawn").Pool(min(a.workers, len(jobs)), maxtasksperchild=1) as pool:
        rows = pool.map(design, jobs, chunksize=1)
    show(rows)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", a.out)
