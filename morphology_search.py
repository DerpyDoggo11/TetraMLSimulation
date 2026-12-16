#!/usr/bin/env python3
"""Actuator-layout search: which tetrahelix design (how many actuators, what stroke) is the most
COST-EFFECTIVE for the room-cleanup task -- i.e. fewest/cheapest actuators that still reach, curl
around obstacles, and manipulate "relatively successfully".

Rather than train a full DRL policy per candidate (hours each), this does a fast QUASI-STATIC
WORKSPACE SCREEN that reuses the calibrated MuJoCo model (tetrasnake.build_xml): for each design we
sample its actuator space, let the truss settle, and measure what the body can physically do. That
cheaply ranks designs; you then confirm the top 1-2 with real RL (vast/run.sh --nodes <n>).

The design knobs:
  * n_nodes  -> actuator COUNT is fixed by the isostatic tetrahelix at 3n-6 (each actuator = 1 shape DOF).
  * stroke   -> per-actuator travel (longer screw = more reach per actuator, slightly more cost/mass).

Capability metrics (per design), all from settled physics (includes real self-collision):
  reach      95th-pct tip distance from the base  (can it get across the desk/around the body)
  dexterity  convex-hull volume of reachable tip points  (manipulation workspace)
  wrap       frac. of poses whose tip curls BACK past the base  (reach-around-to-grab, like an arm)
  usable     frac. of sampled poses that are self-collision-free  (actually drivable range)
Cost metric:
  $ ~= n_actuators * (motor+screw unit price) + stroke length premium.  Fewer, shorter = cheaper.

Run:   python morphology_search.py                 (full grid, ~a few min on CPU)
       python morphology_search.py --samples 150 --nodes 6 7 8 9 10 12
Writes runs/morphology/{results.csv,morphology.png} and prints a Pareto recommendation.
"""
import argparse
import csv
import itertools
import json
import os
import time

import numpy as np

import tetrasnake as T

# --- cost model (USD, rough BOM from image.png: N20 gearmotor + M3 lead screw + nut tube + node hub) ---
UNIT_ACTUATOR = 6.0        # one actuator assembly: ~$4 N20 gearmotor + ~$2 screw/nut/clevis
STROKE_PREMIUM = 20.0      # $/m of stroke beyond the 55 mm baseline (longer screw + travel)
NODE_COST = 1.5            # 3D-printed hub + wiring per node


def settle(m, d, mujoco, ctrl, n_steps=250):
    """Drive actuators to `ctrl` and step to quasi-static equilibrium; return node world positions."""
    import numpy as _np
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0
    d.ctrl[:] = ctrl
    for _ in range(n_steps):
        mujoco.mj_step(m, d)
    nodes = [m.body(f"n{i}").id for i in range(m.nbody) if _has_body(m, f"n{i}")]
    return _np.asarray(d.xpos[nodes])


def _has_body(m, name):
    try:
        m.body(name)
        return True
    except KeyError:
        return False


def seg_seg_dist(p1, q1, p2, q2):
    """Min distance between segments p1q1 and p2q2 (Ericson RTCD), vectorized over leading axes."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = np.sum(d1 * d1, -1); e = np.sum(d2 * d2, -1); f = np.sum(d2 * r, -1)
    c = np.sum(d1 * r, -1); b = np.sum(d1 * d2, -1)
    den = a * e - b * b
    s = np.where(den > 1e-12, np.clip((b * f - c * e) / np.where(den > 1e-12, den, 1), 0, 1), 0.0)
    t = (b * s + f) / np.where(e > 1e-12, e, 1)
    t = np.clip(t, 0, 1)
    s = np.clip((b * t - c) / np.where(a > 1e-12, a, 1), 0, 1)
    cp1 = p1 + s[..., None] * d1
    cp2 = p2 + t[..., None] * d2
    return np.linalg.norm(cp1 - cp2, axis=-1)


def self_collision_free(P, edges, r_strut=T.R_STRUT if hasattr(T, "R_STRUT") else 0.006):
    """True if no two NON-adjacent struts (capsules) interpenetrate (reuse of the RL hitbox model)."""
    E = np.array(edges)
    p = P[E[:, 0]]; q = P[E[:, 1]]
    worst = np.inf
    for a in range(len(E)):
        for b in range(a + 1, len(E)):
            if set(E[a]) & set(E[b]):            # share a node -> legitimately meet, skip
                continue
            dmin = seg_seg_dist(p[a], q[a], p[b], q[b])
            worst = min(worst, float(dmin))
    return worst > 2 * 0.006                       # strut radius sum


def evaluate(n_nodes, stroke, samples, seed, mujoco):
    """Quasi-static workspace screen for one design -> capability + cost metrics."""
    import mujoco as mj
    old_stroke = T.STROKE
    T.STROKE = stroke                              # build_xml reads module-level STROKE/limits
    T.L_MAX = T.L_MIN + stroke
    try:
        P0 = T.beam_pose(n_nodes)
        m = mj.MjModel.from_xml_string(T.build_xml(P0, rl=True))
        d = mj.MjData(m)
        edges = T.chain_edges(n_nodes)
        rng = np.random.default_rng(seed)
        base0 = P0[:2].mean(0)
        tips, usable, wrap = [], 0, 0
        axis = (P0[-1] - P0[0])[:2]; axis /= (np.linalg.norm(axis) + 1e-9)
        for _ in range(samples):
            ctrl = rng.uniform(0, stroke, m.nu)
            P = settle(m, d, mj, ctrl)
            if not np.isfinite(P).all():
                continue
            tip, base = P[-1], P[:2].mean(0)
            tips.append(tip)
            if self_collision_free(P, edges):
                usable += 1
            # "wrap": tip has curled back behind the base along the body axis (reach-around-to-grab)
            if np.dot((tip[:2] - base[:2]), axis) < -0.02:
                wrap += 1
        tips = np.array(tips)
        reach = float(np.percentile(np.linalg.norm(tips[:, :2] - base0[:2], axis=1), 95)) if len(tips) else 0.0
        try:
            from scipy.spatial import ConvexHull
            dex = float(ConvexHull(tips).volume) if len(tips) >= 8 else 0.0
        except Exception:
            dex = 0.0
        n_act = len(edges)
        cost = n_act * UNIT_ACTUATOR + n_nodes * NODE_COST + max(0.0, stroke - 0.055) * STROKE_PREMIUM * n_act
        return {"n_nodes": n_nodes, "actuators": n_act, "stroke_mm": round(stroke * 1e3, 1),
                "reach_m": round(reach, 3), "dexterity_L": round(dex * 1e3, 2),
                "wrap_frac": round(wrap / max(1, len(tips)), 3),
                "usable_frac": round(usable / max(1, len(tips)), 3),
                "cost_usd": round(cost, 2)}
    finally:
        T.STROKE = old_stroke
        T.L_MAX = T.L_MIN + old_stroke


def score(r):
    """Composite capability (0..~1) and cost-effectiveness. Reach & dexterity normalized in-grid later."""
    return r["reach_m"] * (0.5 + 0.5 * r["usable_frac"]) * (0.6 + 0.8 * r["wrap_frac"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", type=int, nargs="+", default=[6, 7, 8, 9, 10, 12])
    ap.add_argument("--strokes", type=float, nargs="+", default=[0.040, 0.055, 0.075])  # metres
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/morphology")
    a = ap.parse_args()
    import mujoco
    os.makedirs(a.out, exist_ok=True)
    rows, t0 = [], time.time()
    for n, s in itertools.product(a.nodes, a.strokes):
        r = evaluate(n, s, a.samples, a.seed, mujoco)
        cap = score(r)
        r["capability"] = round(cap, 4)
        r["cap_per_usd"] = round(cap / r["cost_usd"], 5)
        rows.append(r)
        print(f"n={n:2d} act={r['actuators']:2d} stroke={r['stroke_mm']:4.0f}mm  reach={r['reach_m']:.3f}m "
              f"dex={r['dexterity_L']:6.2f}L wrap={r['wrap_frac']:.2f} usable={r['usable_frac']:.2f} "
              f"${r['cost_usd']:6.2f}  cap={cap:.3f}  cap/$={r['cap_per_usd']:.4f}", flush=True)
    # write CSV
    keys = ["n_nodes", "actuators", "stroke_mm", "reach_m", "dexterity_L", "wrap_frac",
            "usable_frac", "cost_usd", "capability", "cap_per_usd"]
    with open(os.path.join(a.out, "results.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
    # Pareto frontier: designs not dominated (cheaper AND more capable by another)
    pareto = [r for r in rows if not any(o["cost_usd"] <= r["cost_usd"] and o["capability"] > r["capability"]
                                         and (o["cost_usd"] < r["cost_usd"] or o["capability"] > r["capability"])
                                         for o in rows if o is not r)]
    best_cost_eff = max(rows, key=lambda r: r["cap_per_usd"])
    rec = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed_s": round(time.time() - t0, 1),
           "best_cost_effective": best_cost_eff,
           "pareto": sorted(pareto, key=lambda r: r["cost_usd"]), "all": rows}
    json.dump(rec, open(os.path.join(a.out, "recommendation.json"), "w"), indent=2)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 5))
        xs = [r["cost_usd"] for r in rows]; ys = [r["capability"] for r in rows]
        sc = ax.scatter(xs, ys, c=[r["n_nodes"] for r in rows], cmap="viridis", s=60)
        for r in rows:
            ax.annotate(f"{r['n_nodes']}n/{r['stroke_mm']:.0f}", (r["cost_usd"], r["capability"]),
                        fontsize=7, xytext=(3, 3), textcoords="offset points")
        pf = sorted(pareto, key=lambda r: r["cost_usd"])
        ax.plot([r["cost_usd"] for r in pf], [r["capability"] for r in pf], "r--", lw=1, label="Pareto frontier")
        ax.set_xlabel("estimated cost (USD)"); ax.set_ylabel("task capability (reach x wrap x usable)")
        ax.set_title("Tetrahelix actuator-layout search"); ax.legend()
        fig.colorbar(sc, label="n_nodes"); fig.tight_layout()
        fig.savefig(os.path.join(a.out, "morphology.png"), dpi=110)
        print("wrote", os.path.join(a.out, "morphology.png"))
    except Exception as e:
        print("plot skipped:", e)
    print(f"\nBEST COST-EFFECTIVE: {best_cost_eff['n_nodes']} nodes / {best_cost_eff['actuators']} actuators "
          f"/ {best_cost_eff['stroke_mm']:.0f} mm stroke  (${best_cost_eff['cost_usd']}, cap/$ "
          f"{best_cost_eff['cap_per_usd']})")
    print("Confirm the top design with real RL:  bash vast/run.sh --nodes", best_cost_eff["n_nodes"])
    print("Results ->", a.out)


if __name__ == "__main__":
    main()
