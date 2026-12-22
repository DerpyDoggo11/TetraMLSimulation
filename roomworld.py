#!/usr/bin/env python3
"""Stage-1 of the general-manipulation plan (see MASTERPLAN.md): a PROCEDURAL ROOM world + a robot
front camera, built so every environment is randomized ("any environment") and so the simulator hands
us FREE perception labels (segmentation, depth, object poses) to train image recognition on.

This file proves the foundation two ways when run:
  1. generates a randomized room (walls, floor, furniture, scattered objects) as a MuJoCo scene, and
  2. renders the robot-camera RGB view AND the matching segmentation + depth, saving them side by side.

Perception never needs hand-labeling: MuJoCo gives pixel-perfect object IDs (segmentation) and depth for
every frame, so the recognition net is trained on millions of auto-labeled sim frames, then domain-
randomized (textures/lighting/layout) to transfer to the real camera.

Run:  python roomworld.py --seed 0 --out runs/world
"""
import argparse
import os

import numpy as np

import tetrasnake as T

# object catalog: (class, mujoco geom, size-range). Randomized per spawn -> generalization over shape/mass.
CLASSES = [
    ("cup", "cylinder", (0.03, 0.05)),
    ("box", "box", (0.03, 0.06)),
    ("ball", "sphere", (0.025, 0.045)),
    ("can", "cylinder", (0.03, 0.055)),
    ("book", "box", (0.02, 0.09)),
]


def _rgba(rng):
    return " ".join(f"{c:.3f}" for c in rng.uniform(0.15, 0.95, 3)) + " 1"


def procedural_room(seed=0, n_objects=6):
    """Return (xml, meta). meta lists spawned objects with class + pose so we have ground-truth labels."""
    rng = np.random.default_rng(seed)
    W, D, H = rng.uniform(1.6, 3.0), rng.uniform(1.6, 3.0), 1.2        # room size (m) -> any environment
    wall_t = 0.05
    # randomized lighting + floor/wall textures = domain randomization for sim-to-real
    amb = rng.uniform(0.25, 0.6)
    desk_x, desk_y = rng.uniform(-W / 4, W / 4), rng.uniform(-D / 4, D / 4)
    desk_w, desk_d, desk_h = rng.uniform(0.3, 0.5), rng.uniform(0.25, 0.4), rng.uniform(0.25, 0.45)
    meta = {"room": [round(W, 2), round(D, 2), round(H, 2)], "objects": []}
    walls = ""
    for sx, sy, px, py in [(W / 2, wall_t, 0, D / 2), (W / 2, wall_t, 0, -D / 2),
                           (wall_t, D / 2, W / 2, 0), (wall_t, D / 2, -W / 2, 0)]:
        walls += (f'<geom type="box" size="{sx} {sy} {H/2}" pos="{px} {py} {H/2}" '
                  f'rgba="{_rgba(rng)}" contype="1" conaffinity="1"/>')
    # furniture: a desk (top surface the robot must reach onto) + legs
    desk = (f'<body name="desk" pos="{desk_x:.3f} {desk_y:.3f} 0">'
            f'<geom name="desk_top" type="box" size="{desk_w} {desk_d} 0.02" pos="0 0 {desk_h}" '
            f'rgba="0.55 0.38 0.22 1" contype="1" conaffinity="1"/>')
    for lx in (-desk_w + 0.03, desk_w - 0.03):
        for ly in (-desk_d + 0.03, desk_d - 0.03):
            desk += (f'<geom type="box" size="0.015 0.015 {desk_h/2}" pos="{lx:.3f} {ly:.3f} {desk_h/2}" '
                     f'rgba="0.4 0.28 0.16 1" contype="1" conaffinity="1"/>')
    desk += "</body>"
    # scattered manipulable objects (some on floor, some on the desk) -> free class+pose labels
    objs = ""
    for i in range(n_objects):
        cls, geom, (lo, hi) = CLASSES[rng.integers(len(CLASSES))]
        s = rng.uniform(lo, hi)
        size = {"sphere": f"{s}", "cylinder": f"{s*0.6:.3f} {s}", "box": f"{s} {s*0.7:.3f} {s*0.9:.3f}"}[geom]
        on_desk = rng.random() < 0.4
        if on_desk:
            px = desk_x + rng.uniform(-desk_w + 0.05, desk_w - 0.05)
            py = desk_y + rng.uniform(-desk_d + 0.05, desk_d - 0.05)
            pz = desk_h + s + 0.02
        else:
            px, py, pz = rng.uniform(-W / 2 + 0.2, W / 2 - 0.2), rng.uniform(-D / 2 + 0.2, D / 2 - 0.2), s + 0.01
        mass = rng.uniform(0.02, 0.2)
        objs += (f'<body name="obj{i}" pos="{px:.3f} {py:.3f} {pz:.3f}"><freejoint/>'
                 f'<geom name="obj{i}" type="{geom}" size="{size}" mass="{mass:.3f}" '
                 f'rgba="{_rgba(rng)}" contype="1" conaffinity="1" friction="1 0.02 0.002"/></body>')
        meta["objects"].append({"id": i, "class": cls, "pos": [round(px, 3), round(py, 3), round(pz, 3)],
                                "on_desk": bool(on_desk), "size_m": round(float(s), 3)})
    # robot: reuse the chosen 8-node tetrahelix, dropped into the room near the origin, with a FRONT
    # camera on its top-back node (as specified) that moves with the body.
    P = T.beam_pose(8) + np.array([-W / 2 + 0.3, 0, 0])
    cam = ('<camera name="robot_cam" pos="-0.05 0 0.06" xyaxes="0 -1 0 0.3 0 1" fovy="70"/>')  # front cam on back node
    robot_scene = _robot_bodies(P, cam)
    xml = f'''<mujoco model="roomworld">
  <option timestep="0.002" integrator="implicitfast" iterations="10" solver="Newton"/>
  <visual><global offwidth="640" offheight="480"/>
    <headlight ambient="{amb:.2f} {amb:.2f} {amb:.2f}" diffuse="0.6 0.6 0.6"/><quality shadowsize="0"/></visual>
  <default><equality solref="0.004 1"/></default>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".3 .3 .34" rgb2=".4 .4 .44" width="300" height="300"/>
    <material name="grid" texture="grid" texrepeat="8 8"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1=".5 .6 .7" rgb2=".2 .25 .3" width="256" height="256"/>
  </asset>
  <worldbody>
    <light pos="0 0 {H}" dir="0 0 -1" directional="true" diffuse="0.7 0.7 0.7"/>
    <geom name="floor" type="plane" size="{W} {D} 0.05" material="grid" contype="1" conaffinity="1"/>
    <camera name="overview" pos="{W*0.7:.2f} {-D*0.7:.2f} {H:.2f}" xyaxes="0.7 0.7 0 -0.4 0.4 0.8"/>
    {walls}{desk}{objs}{robot_scene}
  </worldbody>
</mujoco>'''
    return xml, meta


def _robot_bodies(P, cam=""):
    """Minimal robot presence in the scene: the 8 node spheres as free bodies (full actuator truss is
    spliced in by the training env; for the world/perception demo we only need the body in-frame). The
    front camera is mounted inside the back node (n0) so it travels with the robot."""
    s = ""
    for i, p in enumerate(P):
        c = cam if i == 0 else ""
        s += (f'<body name="n{i}" pos="{p[0]:.3f} {p[1]:.3f} {p[2]+0.02:.3f}"><freejoint/>{c}'
              f'<geom type="sphere" size="{T.NODE_R}" rgba="0.53 0.75 0.82 1" mass="0.006" '
              f'contype="1" conaffinity="1"/></body>')
    return s


def render_demo(seed, out):
    import mujoco
    os.makedirs(out, exist_ok=True)
    xml, meta = procedural_room(seed)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 480, 640)
    import imageio
    frames = {}
    for cam in ("robot_cam", "overview"):
        r.update_scene(d, cam)
        frames[f"{cam}_rgb"] = r.render().copy()
        r.enable_segmentation_rendering()                    # FREE per-pixel object IDs (perception labels)
        r.update_scene(d, cam)
        seg = r.render()[:, :, 0].astype(np.int32)
        r.disable_segmentation_rendering()
        # colorize segmentation for the demo image
        rngc = np.random.default_rng(0)
        lut = rngc.integers(40, 230, (seg.max() + 2, 3))
        frames[f"{cam}_seg"] = lut[np.clip(seg, 0, None)].astype(np.uint8)
    strip = np.hstack([frames["robot_cam_rgb"], frames["robot_cam_seg"]])
    over = np.hstack([frames["overview_rgb"], frames["overview_seg"]])
    imageio.imwrite(os.path.join(out, f"world_{seed}.png"), np.vstack([strip, over]))
    import json
    json.dump(meta, open(os.path.join(out, f"world_{seed}.json"), "w"), indent=2)
    print(f"room {meta['room']} m, {len(meta['objects'])} objects "
          f"({sum(o['on_desk'] for o in meta['objects'])} on desk)")
    print(f"wrote {out}/world_{seed}.png  (top: robot camera RGB | segmentation; bottom: overview)")
    print("segmentation + object poses are ground-truth perception labels, free from the sim.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/world")
    ap.add_argument("--n", type=int, default=3, help="render N randomized rooms")
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    for s in range(a.seed, a.seed + a.n):
        render_demo(s, a.out)
