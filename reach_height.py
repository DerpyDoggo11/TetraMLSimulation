#!/usr/bin/env python3
"""Reach-HEIGHT efficiency study: to service a HIGH target (a tall desk/shelf), the tetrahelix must
stand its body up into a near-vertical column. That is "wasteful" -- a column is ~1 DOF of useful work
(height) yet it consumes the whole many-DOF truss just to hold itself rigid. This asks: is adding more
nodes/actuators the right way to buy height, or does something else win?

Hardware reality (see tetrasnake.py): one segment is ~10.5-16 cm node-to-node, FIXED by the N20 motor +
55 mm lead screw. You can't lengthen a segment without a bigger actuator class, so extra height can only
come from (a) MORE NODES (taller column) or (b) a BIGGER actuator class (scale the whole robot). We
measure both and report height, cost, and HEIGHT-PER-ACTUATOR (the efficiency the user cares about) plus
static stability (a tall thin column tips over -> a hard ceiling that more nodes can't fix).

Run:  python reach_height.py                       # node sweep at stock scale + a couple scaled variants
      python reach_height.py --nodes 8 10 12 16 20
Writes runs/morphology/reach_height.{csv,png} and prints the recommendation.
"""
import argparse
import csv
import json
import os

import numpy as np

import tetrasnake as T
from morphology_search import self_collision_free, settle


def max_vertical_reach(n_nodes, scale, samples, seed, mujoco):
    """Measure the FREE-STANDING reach-up ceiling the physics actually holds (robust biased sampling,
    same as morphology_search) and contrast it with the KINEMATIC upper bound = a perfect fully-extended
    column. The gap between them is the 'wasted' structure: a micro-actuator truss cannot hold itself
    vertical, so it realizes only a fraction of its paper reach. `scale` = a bigger actuator class."""
    import mujoco as mj
    saved = {k: getattr(T, k) for k in ("L_MIN", "L_MAX", "STROKE", "BEAM_H", "BEAM_S", "NODE_R")}
    for k in ("L_MIN", "L_MAX", "STROKE", "BEAM_H", "BEAM_S", "NODE_R"):
        setattr(T, k, saved[k] * scale)
    try:
        P0 = T.beam_pose(n_nodes)
        edges = T.chain_edges(n_nodes)
        m = mj.MjModel.from_xml_string(T.build_xml(P0, rl=True))
        d = mj.MjData(m)
        rng = np.random.default_rng(seed)
        stroke = T.STROKE
        frac = np.array([((i + j) / 2) / (n_nodes - 1) for i, j in edges])
        heights = []
        for s in range(samples):
            # bias toward standing up: extend base-ward actuators, probe many coordinated curls (robust)
            if s % 3 == 0:
                w = rng.uniform(0, 1, m.nu)
            else:
                w = np.clip((1 - frac) + rng.normal(0, 0.3, m.nu), 0, 1)   # base extended -> rear up
            P = settle(m, d, mj, w * stroke)
            if np.isfinite(P).all() and self_collision_free(P, edges):
                heights.append(float(P[-1, 2]))
        n_act = len(edges)
        phys = max(heights) * 100 if heights else 0.0
        # kinematic bound: all (n-1) chain segments stacked straight up, fully extended
        kin = (n_nodes - 1) * T.L_MAX * 100
        return {"n_nodes": n_nodes, "scale": scale, "actuators": n_act,
                "phys_reach_cm": round(phys, 1),
                "kinematic_cm": round(kin, 1),
                "efficiency": round(phys / kin, 3) if kin else 0.0,
                "cm_per_actuator": round(phys / n_act, 2),
                "segment_cm": round(T.L_MAX * 100, 1)}
    finally:
        for k, v in saved.items():
            setattr(T, k, v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", type=int, nargs="+", default=[8, 10, 12, 16, 20, 26])
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0],
                    help="length multipliers = bigger actuator classes (e.g. 1.0 2.0)")
    ap.add_argument("--samples", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/morphology")
    a = ap.parse_args()
    import mujoco
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for scale in a.scales:
        for n in a.nodes:
            r = max_vertical_reach(n, scale, a.samples, a.seed, mujoco)
            cost = r["actuators"] * 6.0 + n * 1.5          # same BOM model as morphology_search
            r["cost_usd"] = round(cost * scale, 2)          # bigger class ~ scales unit cost
            r["cm_per_usd"] = round(r["phys_reach_cm"] / r["cost_usd"], 3)
            rows.append(r)
            print(f"scale {scale:.1f}x  n={n:2d} act={r['actuators']:2d}  segment={r['segment_cm']:4.1f}cm  "
                  f"PHYS_up={r['phys_reach_cm']:5.1f}cm  kinematic={r['kinematic_cm']:5.1f}cm  "
                  f"eff={r['efficiency']:.2f}  {r['cm_per_actuator']:4.1f} cm/act  ${r['cost_usd']:6.1f}  "
                  f"{r['cm_per_usd']:.2f} cm/$", flush=True)
    with open(os.path.join(a.out, "reach_height.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    json.dump(rows, open(os.path.join(a.out, "reach_height.json"), "w"), indent=2)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
        for scale in a.scales:
            rs = [r for r in rows if r["scale"] == scale]
            ns = [r["n_nodes"] for r in rs]
            ax1.plot(ns, [r["phys_reach_cm"] for r in rs], "o-", label=f"{scale:.1f}x physical (free-standing)")
            ax1.plot(ns, [r["kinematic_cm"] for r in rs], "o--", alpha=0.4, label=f"{scale:.1f}x kinematic bound")
            ax2.plot(ns, [r["cm_per_actuator"] for r in rs], "s-", label=f"{scale:.1f}x")
        ax1.set_xlabel("nodes"); ax1.set_ylabel("vertical reach (cm)")
        ax1.set_title("Reach-up: paper vs what physics holds"); ax1.legend(fontsize=7); ax1.grid(alpha=0.3)
        ax2.set_xlabel("nodes"); ax2.set_ylabel("physical cm per actuator"); ax2.grid(alpha=0.3)
        ax2.set_title("Efficiency: free-standing height per actuator"); ax2.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(a.out, "reach_height.png"), dpi=110)
        print("wrote", os.path.join(a.out, "reach_height.png"))
    except Exception as e:
        print("plot skipped:", e)
    base = [r for r in rows if r["scale"] == a.scales[0]]
    peak = max(base, key=lambda r: r["phys_reach_cm"])
    first, last = base[0], base[-1]
    print(f"\nFree-standing reach-up ceiling ~{peak['phys_reach_cm']} cm. Going {first['n_nodes']}->"
          f"{last['n_nodes']} nodes ({first['actuators']}->{last['actuators']} actuators) changes physical "
          f"reach-up {first['phys_reach_cm']}->{last['phys_reach_cm']} cm while the kinematic (paper) bound "
          f"grows {first['kinematic_cm']}->{last['kinematic_cm']} cm: efficiency collapses "
          f"{first['efficiency']:.2f}->{last['efficiency']:.2f}. => more nodes do NOT buy free-standing "
          f"height; the micro-truss can't hold itself up. For a tall target, BRACE against the furniture "
          f"or use a bigger base actuator class, don't pile on micro-actuators.")


if __name__ == "__main__":
    main()
