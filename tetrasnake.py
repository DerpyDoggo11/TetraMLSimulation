"""Tetrahelix snake robot: 21 lead-screw linear actuators, single pick-and-place test.

Topology: Boerdijk-Coxeter tetrahelix, 9 nodes, edges (i,i+1),(i,i+2),(i,i+3) -> 21 edges.
3*9 - 6 = 21, so the truss is isostatic: every actuator adds exactly one shape DOF,
no actuator fights another, and no shape DOF is unactuated.

Run:  python tetrasnake.py                  (interactive viewer, local)
      python tetrasnake.py --video out.mp4   (headless render; Kaggle: see kaggle_tetrasnake.ipynb)
"""
import argparse
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull

# ---------------- actuator geometry (N20 gear motor + 55 mm M3 lead screw, see image.png) -------------
NODE_R = 0.008            # 3D-printed node hub radius
CLEVIS = 0.009            # node centre -> motor back face
MOTOR = (0.012, 0.010, 0.0275)   # 12 x 10 mm section, 15 mm motor + 12.5 mm gearbox
SCREW_LEN, SCREW_R = 0.055, 0.0015
TUBE_LEN, TUBE_R = 0.060, 0.0035  # nut tube riding on the screw
STROKE = 0.055
SCREW_START = CLEVIS + MOTOR[2]                   # 0.0365
L_MIN = SCREW_START + TUBE_LEN + 0.0085           # 0.105 node-to-node, fully retracted
L_MAX = L_MIN + STROKE                            # 0.160 fully extended
MAX_SPEED = 0.010         # m/s lead-screw speed (~1200 rpm at 0.5 mm pitch). Calibration knob.
KP, KV = 40000.0, 400.0    # position servo stand-in for the non-backdrivable screw
F_MAX = 40.0              # N per actuator
TIP_GAIN = 5.0            # 1/s, tip-position feedback (0 = pure open loop)

# ---------------- topology ----------------
N = 9


def chain_edges(n):
    """Tetrahelix: node i joins i+1, i+2, i+3. One extra node = one extra section = 3 actuators,
    and 3n-6 actuators for n nodes keeps the truss isostatic (each actuator = one DOF)."""
    return [(i, i + k) for k in (1, 2, 3) for i in range(n - k)]


EDGES = chain_edges(N)
TIP = 8                   # head node = hook
TIP_EDGES = [k for k, (i, j) in enumerate(EDGES) if j == TIP]

# ---------------- task scene ----------------
# A tetrahelix end face cannot be turned horizontal around a cup with a 1.52 stroke ratio while the body
# stays statically stable, so the tip node hooks the handle of a large mug instead.
MUG_R, MUG_H, MUG_M = 0.040, 0.100, 0.05     # 80 mm diameter, 100 mm tall, 50 g
HANDLE_OUT, HANDLE_Z, HANDLE_BAR = 0.040, (0.035, 0.085), 0.004
HOOK_IN = MUG_R + 0.018                      # hook point: middle of the handle opening (radial)
HOOK_YAW, HOOK_PITCH = np.radians(-20), np.radians(15)   # tip enters ~+x, yawed away from the mug, tilted up
HOOK_DIR = np.array([np.cos(HOOK_YAW), np.sin(HOOK_YAW), 0])
HOOK_AXIS = np.cos(HOOK_PITCH) * HOOK_DIR + [0, 0, np.sin(HOOK_PITCH)]
HANDLE_DIR = np.array([-HOOK_DIR[1], HOOK_DIR[0], 0])   # mug centre -> handle (horizontal)
HOOK_XY = np.array([0.340, 0.010])           # middle of the handle opening
MUG_XY = HOOK_XY - HOOK_IN * HANDLE_DIR[:2]
TABLE_XY, TABLE_HALF, TABLE_H = MUG_XY + [0, -0.125], np.array([0.055, 0.05]), 0.035
FAR = np.array([9.0, 9.0])


# ---------------- kinematics / IK (node-position space) ----------------
TETS = [tuple(range(k, k + 4)) for k in range(N - 3)]
EI, EJ = np.array(EDGES).T
TS = np.linspace(0.08, 0.92, 7)
# Rest pose: tetrahelix straightened into a triangular beam lying on its side.
# Strand k = nodes i with i%3==k; strands 0 and 1 on the floor, strand 2 on top.
BEAM_H, BEAM_S = 0.040, 0.110            # axial step per node, cross-section side
_YZ = np.array([[0, 0], [BEAM_S, 0], [BEAM_S / 2, BEAM_S * np.sqrt(3) / 2]])
def beam_pose(n):
    return np.array([[i * BEAM_H, _YZ[i % 3, 0], _YZ[i % 3, 1] + NODE_R] for i in range(n)])


REST = beam_pose(N)
TAIL = REST[:2]                          # nodes 0,1 are the anchor feet (friction-held)
NT = len(TAIL)
SUPPORT = [3, 4, 6]                        # extra feet kept on the floor during manipulation


def lengths(P):
    return np.linalg.norm(P[EJ] - P[EI], axis=1)


def com(P, load=False):
    m_node, m_act = 0.006, 0.015
    pts = np.vstack([P, (P[EI] + P[EJ]) / 2])
    w = np.concatenate([np.full(N, m_node), np.full(21, m_act)])
    if load:
        pts, w = np.vstack([pts, P[TIP]]), np.append(w, MUG_M)
    return (pts * w[:, None]).sum(0) / w.sum()


def _parts(x, task):
    """Equality (==0) and inequality (>=0) constraint vectors for one IK waypoint."""
    P = np.vstack([TAIL, x.reshape(-1, 3)])
    L = lengths(P)
    eq = [P[TIP] - task["target"], P[SUPPORT, 2] - NODE_R]
    ineq = [L - L_MIN - 0.002, L_MAX - 0.002 - L]
    for a, b, c, d in TETS:   # keep every tetrahedron right-handed and non-flat
        A, B, C, D = P[[a, b, c, d]]
        ineq.append([np.cross(B - A, C - A) @ (D - A) / 0.12**3 - 0.2])
    if task.get("cone"):      # edges into the tip trail behind it so they thread the handle
        u = P[TIP] - P[EI[TIP_EDGES]]
        ineq.append(u @ HOOK_AXIS / np.linalg.norm(u, axis=1) - np.cos(np.radians(task["cone"])))
    S = P[EI][:, None] + TS[None, :, None] * (P[EJ] - P[EI])[:, None]          # 21 x 7 x 3 samples
    ineq += [S[..., 2].ravel() - NODE_R + 0.001, P[:, 2] - NODE_R + 0.001]
    d = np.abs(S[..., :2] - TABLE_XY) - TABLE_HALF - 0.012
    ineq.append(np.maximum(d.max(-1), S[..., 2] - TABLE_H - 0.012).ravel())
    mug = task.get("mug_xy", MUG_XY)
    rad = np.linalg.norm(S[..., :2] - mug, axis=-1) - MUG_R - 0.006
    ineq.append(np.maximum(rad, S[..., 2] - MUG_H - 0.006).ravel())
    # static stability: CoM over the support polygon (feet 0,1 + SUPPORT)
    hull = ConvexHull(P[[0, 1] + SUPPORT, :2])
    c = com(P, task.get("load", False))[:2]
    ineq.append([-(hull.equations[:, :2] @ c + hull.equations[:, 2]).max() - 0.010])
    return np.concatenate([np.ravel(v) for v in eq]), np.concatenate([np.ravel(v) for v in ineq])


def violation(x, task):
    e, i = _parts(x, task)
    return max(np.abs(e).max(), -min(i.min(), 0))


def solve(task, prev_P, tries=3, seed=0):
    """Closest feasible pose (in node space) to prev_P that satisfies the waypoint task."""
    x0 = prev_P[NT:].ravel()
    cons = [{"type": "eq", "fun": lambda x: _parts(x, task)[0]},
            {"type": "ineq", "fun": lambda x: _parts(x, task)[1]}]
    rng, best = np.random.default_rng(seed), None
    for t in range(tries):
        start = x0 + (rng.normal(0, 0.02, x0.shape) if t else 0)
        res = minimize(lambda x: 100 * np.sum((x - x0) ** 2), start, method="SLSQP",
                       constraints=cons, options={"maxiter": 300, "ftol": 1e-10})
        v = violation(res.x, task)
        if best is None or v < best[1]:
            best = (res.x, v)
        if v < 1e-4:
            break
    return np.vstack([TAIL, best[0].reshape(-1, 3)]), best[1]


def cone_angle(P):
    """Largest angle (deg) between HOOK_AXIS and the edges entering the tip."""
    u = P[TIP] - P[EI[TIP_EDGES]]
    return np.degrees(np.arccos(np.clip(u @ HOOK_AXIS / np.linalg.norm(u, axis=1), -1, 1))).max() + 0.5


def move(P, task, steps=6):
    """Continuation: walk the tip in small steps from pose P to task["target"]. Returns list of poses."""
    p0, target = P[TIP].copy(), np.asarray(task["target"], float)
    c0 = cone_angle(P)
    out = []
    for a in np.linspace(0, 1, steps + 1)[1:]:
        sub = dict(task, target=p0 + a * (target - p0))
        if task.get("cone"):
            sub["cone"] = max(task["cone"], c0 + a * (task["cone"] - c0))
        P, v = solve(sub, P)
        if v > 1e-3:
            raise RuntimeError(f"IK infeasible at {np.round(p0 + a * (target - p0), 3)} (violation {v:.4f})")
        out.append(P)
    return out


# ---------------- MuJoCo model ----------------
def _quat_z_to(v):
    v = v / np.linalg.norm(v)
    axis = np.cross([0, 0, 1], v)
    s, c = np.linalg.norm(axis), v[2]
    if s < 1e-9:
        return [1, 0, 0, 0] if c > 0 else [0, 1, 0, 0]
    ang = np.arctan2(s, c)
    axis /= s
    return [np.cos(ang / 2), *(np.sin(ang / 2) * axis)]


CAM_EYE, CAM_AT = np.array([0.62, -0.42, 0.36]), np.array([0.22, 0.05, 0.03])


def _lookat(eye, at):
    fwd = (at - eye) / np.linalg.norm(at - eye)
    x = np.cross(fwd, [0, 0, 1])
    x /= np.linalg.norm(x)
    return [*x, *np.cross(x, fwd)]


def f(v):
    return " ".join(f"{x:.6g}" for x in np.ravel(v))


def build_xml(P, rl=False, strokes=None):
    """Each actuator = motor/gearbox/screw body on a ball joint at node i + nut-tube body on a slide
    joint, whose tip is pinned to node j by a `connect` equality (spherical joint). Nodes are free bodies.
    rl=True: MJX-friendly training model - no mug/table, only node spheres collide, cheaper solver.
    strokes: optional per-edge stroke array (metres); lets back actuators be longer than front ones so
    the robot can rear up onto a desk. Retracted length L_MIN is unchanged (same tube); only the far
    travel differs (= a longer lead screw). Defaults to the uniform global STROKE for every actuator."""
    mot, gb = 0.015, 0.0125
    hx, hy = MOTOR[0] / 2, MOTOR[1] / 2
    rob = 'contype="2" conaffinity="0" condim="3" friction="1 0.01 0.001"'
    link = 'contype="0" conaffinity="0"' if rl else rob   # actuator bodies: visual-only when training
    mug = 'rgba=".95 .95 .92 1" contype="1" conaffinity="3" condim="4" friction="0.9 0.02 0.002"'
    zb, zt = HANDLE_Z[0] - MUG_H / 2, HANDLE_Z[1] - MUG_H / 2
    ho = MUG_R + HANDLE_OUT
    edges = chain_edges(len(P))                   # any node count: 3n-6 actuators
    sk = np.full(len(edges), STROKE) if strokes is None else np.asarray(strokes, float)
    nodes, eqs = [], []
    acts = [f'<position name="a{k}" joint="s{k}" kp="{KP}" kv="{KV}" ctrlrange="0 {sk[k]:.6g}" forcerange="{-F_MAX} {F_MAX}"/>'
            for k in range(len(edges))]   # actuator index == edges index
    for n in range(len(P)):
        bodies = []
        for k, (i, j) in enumerate(edges):
            if i != n:
                continue
            L = np.linalg.norm(P[j] - P[i])
            s0 = L - L_MIN
            bodies.append(f'''
      <body name="h{k}" quat="{f(_quat_z_to(P[j] - P[i]))}">
        <joint name="b{k}" type="ball" damping="0.002" armature="1e-5"/>
        <geom type="cylinder" fromto="0 0 0 0 0 {CLEVIS}" size="0.0025" rgba="0.3 0.34 0.42 1" mass="0.0005" contype="0" conaffinity="0"/>
        <geom type="box" pos="0 0 {CLEVIS + mot / 2}" size="{hx} {hy} {mot / 2}" rgba="0.92 0.93 0.96 1" mass="0.007" {link}/>
        <geom type="box" pos="0 0 {CLEVIS + mot + gb / 2}" size="{hx} {hy} {gb / 2}" rgba="0.6 0.65 0.73 1" mass="0.003" {link}/>
        <geom type="cylinder" fromto="0 0 {SCREW_START} 0 0 {SCREW_START + SCREW_LEN}" size="{SCREW_R}" rgba="0.72 0.75 0.8 1" mass="0.001" {link}/>
        <body name="r{k}" pos="0 0 {s0:.6g}">
          <joint name="s{k}" type="slide" axis="0 0 1" ref="{s0:.6g}" range="0 {sk[k]:.6g}" damping="5" armature="0.05"/>
          <geom type="cylinder" fromto="0 0 {SCREW_START} 0 0 {SCREW_START + TUBE_LEN}" size="{TUBE_R}" rgba="0.51 0.63 0.76 1" mass="0.003" {link}/>
          <geom type="cylinder" fromto="0 0 {SCREW_START + TUBE_LEN} 0 0 {L_MIN}" size="0.0025" rgba="0.3 0.34 0.42 1" mass="0.0005" contype="0" conaffinity="0"/>
        </body>
      </body>''')
            eqs.append(f'<connect body1="r{k}" body2="n{j}" anchor="0 0 {L_MIN}"/>')
        nodes.append(f'''
    <body name="n{n}" pos="{f(P[n])}">
      <freejoint/>
      <geom type="sphere" size="{NODE_R}" rgba="0.53 0.75 0.82 1" mass="0.006" {rob.replace('friction="1', 'friction="1.2')}/>{"".join(bodies)}
    </body>''')
    if rl:
        option = '<option timestep="0.002" integrator="implicitfast" iterations="4" ls_iterations="8" solver="Newton"/>'
        eyeA, eyeB, look = np.array([-0.30, -0.75, 0.55]), np.array([-0.30, 0.75, 0.55]), np.array([0.18, 0, 0.02])
        scene = f'''
    <camera name="track" mode="trackcom" fovy="55" pos="{f(eyeA)}" xyaxes="{f(_lookat(eyeA, look))}"/>
    <camera name="track2" mode="trackcom" fovy="55" pos="{f(eyeB)}" xyaxes="{f(_lookat(eyeB, look))}"/>'''
    else:
        option = '<option timestep="0.001" integrator="implicitfast" iterations="50" solver="Newton" noslip_iterations="3"/>'
        scene = f'''
    <geom name="table" type="box" pos="{f([*TABLE_XY, TABLE_H / 2])}" size="{f([*TABLE_HALF, TABLE_H / 2])}" rgba=".55 .35 .2 1" contype="1" conaffinity="3"/>
    <body name="mug" pos="{f([*MUG_XY, MUG_H / 2 + 0.0005])}" euler="0 0 {np.degrees(np.arctan2(HANDLE_DIR[1], HANDLE_DIR[0])):.6g}">
      <freejoint/>
      <geom name="mug" type="cylinder" size="{MUG_R} {MUG_H / 2}" mass="{MUG_M}" {mug}/>
      <geom type="cylinder" pos="0 0 {MUG_H / 2}" size="{MUG_R - 0.003} 0.0006" rgba=".3 .2 .15 1" contype="0" conaffinity="0" mass="0"/>
      <geom type="capsule" fromto="{MUG_R - 0.003} 0 {zt} {ho} 0 {zt}" size="{HANDLE_BAR}" mass="0.002" {mug}/>
      <geom type="capsule" fromto="{MUG_R - 0.003} 0 {zb} {ho} 0 {zb}" size="{HANDLE_BAR}" mass="0.002" {mug}/>
      <geom type="capsule" fromto="{ho} 0 {zb} {ho} 0 {zt}" size="{HANDLE_BAR}" mass="0.002" {mug}/>
    </body>'''
    return f'''<mujoco model="tetrasnake">
  {option}
  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight ambient="0.5 0.5 0.55" diffuse="0.5 0.5 0.55" specular="0.1 0.1 0.12"/>
    <quality shadowsize="0"/>
  </visual>
  <default><equality solref="0.004 1"/></default>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".17 .19 .24" rgb2=".2 .23 .28" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="20 20" reflectance="0.05"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1=".24 .28 .34" rgb2=".14 .16 .2" width="256" height="256"/>
  </asset>
  <worldbody>
    <light pos="0.2 0 1.5" dir="0 0 -1" directional="true" castshadow="false" diffuse="0.6 0.6 0.65"/>
    <camera name="overview" pos="{f(CAM_EYE)}" xyaxes="{f(_lookat(CAM_EYE, CAM_AT))}"/>
    <geom name="floor" type="plane" size="3 3 .05" material="grid" contype="1" conaffinity="3" friction="1 0.01 0.001"/>
{scene}{"".join(nodes)}
  </worldbody>
  <equality>
    {chr(10).join("    " + e for e in eqs).strip()}
  </equality>
  <actuator>
    {chr(10).join("    " + a for a in acts).strip()}
  </actuator>
</mujoco>'''


def rigidity_rank(P):
    """Rank of the 21 x 27 rigidity matrix. 21 == every actuator is an independent DOF."""
    R = np.zeros((21, 3 * N))
    for k, (i, j) in enumerate(EDGES):
        d = P[i] - P[j]
        R[k, 3 * i:3 * i + 3], R[k, 3 * j:3 * j + 3] = d, -d
    return np.linalg.matrix_rank(R)


# ---------------- task plan ----------------
HOOK_Z = (HANDLE_Z[0] + HANDLE_Z[1]) / 2      # tip height when threading the handle
LIFT_Z = 0.12                                 # tip height while carrying
INSERT = 0.004                                # tip centre past the handle plane (< node r + bar r)


def plan():
    """IK keyframes (node positions) for one pick-and-place. Returns [(label, [poses...]), ...]."""
    D = HOOK_DIR[:2]
    hook_tbl = TABLE_XY + HOOK_IN * HANDLE_DIR[:2]                 # tip xy that puts the mug on the table
    carry = dict(cone=41, load=True, mug_xy=FAR)
    steps = [
        ("approach", dict(target=[*(HOOK_XY - 0.03 * D), HOOK_Z])),
        ("align hook", dict(target=[*(HOOK_XY - 0.03 * D), HOOK_Z], cone=41)),
        ("thread handle", dict(target=[*(HOOK_XY + INSERT * D), HOOK_Z], cone=41)),
        ("lift", dict(target=[*(HOOK_XY + INSERT * D), LIFT_Z], **carry)),
        ("carry", dict(target=[*(hook_tbl + INSERT * D), LIFT_Z], **carry)),
        ("lower", dict(target=[*(hook_tbl + INSERT * D), TABLE_H + HOOK_Z - 0.005], cone=41, mug_xy=FAR)),
        ("withdraw", dict(target=[*(hook_tbl - 0.035 * D), TABLE_H + HOOK_Z - 0.005], mug_xy=FAR)),
    ]
    P, out = REST, []
    for label, task in steps:
        poses = move(P, task)
        print(f"  IK {label:14s} ok  tip={np.round(poses[-1][TIP], 3)}")
        out.append((label, poses))
        P = poses[-1]
    return out


def cached_plan(path="plan_cache.pkl"):
    """plan() is slow (SLSQP); reuse it until this file changes."""
    import hashlib
    import pickle
    key = hashlib.sha1(open(__file__, "rb").read()).hexdigest()
    try:
        with open(path, "rb") as fh:
            k, kf = pickle.load(fh)
        if k == key:
            print("using cached IK plan")
            return kf
    except (OSError, ValueError, EOFError, pickle.UnpicklingError):
        pass
    print("planning (IK, ~2 min)...")
    kf = plan()
    with open(path, "wb") as fh:
        pickle.dump((key, kf), fh)
    return kf


def trajectory(keyframes):
    """Piecewise-linear actuator commands, every actuator limited to MAX_SPEED.
    -> (times, ctrls, planned tip positions, stage labels)"""
    c, p = lengths(REST) - L_MIN, REST[TIP]
    t, times, ctrls, tips, labels = 1.0, [0.0, 1.0], [c, c], [p, p], [(0.0, "settle")]
    for label, poses in keyframes:
        labels.append((t, label))
        for P in poses:
            nxt = lengths(P) - L_MIN
            t += max(np.abs(nxt - c).max() / MAX_SPEED, 0.05)
            times.append(t), ctrls.append(nxt), tips.append(P[TIP])
            c = nxt
        t += 0.5                                 # dwell at each keyframe
        times.append(t), ctrls.append(c), tips.append(tips[-1])
    return np.array(times), np.array(ctrls), np.array(tips), labels


def make_controller(m, d, times, ctrls, tips):
    """Feed-forward IK commands + integral tip-position feedback on the 3 actuators driving the tip.
    The feedback assumes the tip position is sensed (overhead camera / encoders + IMU on the real robot);
    it removes the ~1 cm error that foot slip and joint compliance cause open-loop."""
    import mujoco
    mujoco.mj_forward(m, d)                      # xpos valid before the first step
    nodes = [m.body(f"n{i}").id for i in range(N)]
    corr = np.zeros(21)

    def control():
        t = d.time
        base = np.array([np.interp(t, times, ctrls[:, k]) for k in range(21)])
        ref = np.array([np.interp(t, times, tips[:, i]) for i in range(3)])
        Pn = d.xpos[nodes]
        u = Pn[TIP] - Pn[EI[TIP_EDGES]]
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        corr[TIP_EDGES] = np.clip(corr[TIP_EDGES] + TIP_GAIN * m.opt.timestep * (u @ (ref - Pn[TIP])), -0.03, 0.03)
        d.ctrl[:] = np.clip(base + corr, 0, STROKE)

    return control


def run(video=None, speed=1.0):
    if video and sys.platform != "win32":
        os.environ.setdefault("MUJOCO_GL", "egl")   # headless GPU render (Kaggle); "osmesa" on CPU-only kernels
    import mujoco
    xml = build_xml(REST)
    with open("tetrasnake.xml", "w") as fh:
        fh.write(xml)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    print(f"actuator node-to-node length {L_MIN * 1e3:.0f}-{L_MAX * 1e3:.0f} mm (stroke {STROKE * 1e3:.0f} mm), "
          f"robot mass {m.body_subtreemass[0] - MUG_M:.3f} kg")
    print(f"rigidity rank {rigidity_rank(REST)} / 21 -> every actuator is an independent DOF")
    assert rigidity_rank(REST) == 21
    times, ctrls, tips, labels = trajectory(cached_plan())
    print(f"trajectory: {times[-1]:.1f} s")
    mug = m.body("mug").id

    control = make_controller(m, d, times, ctrls, tips)

    def stage(t):
        return [lab for t0, lab in labels if t0 <= t][-1]

    T_END = times[-1] + 2.0
    if video:
        import imageio
        r = mujoco.Renderer(m, 540, 960)
        writer, fps, next_frame = imageio.get_writer(video, fps=30), 30, 0.0
        while d.time < T_END:
            control()
            mujoco.mj_step(m, d)
            if d.time >= next_frame:
                r.update_scene(d, "overview")
                writer.append_data(r.render())
                next_frame += 1 / fps
        writer.close()
    else:
        import mujoco.viewer
        with mujoco.viewer.launch_passive(m, d) as v:
            v.cam.type, v.cam.fixedcamid = mujoco.mjtCamera.mjCAMERA_FIXED, m.camera("overview").id
            last = ""
            while v.is_running() and d.time < T_END:
                t0 = time.time()
                for _ in range(int(round(1 / 60 / m.opt.timestep))):
                    control()
                    mujoco.mj_step(m, d)
                if stage(d.time) != last:
                    last = stage(d.time)
                    print(f"  t={d.time:5.1f}s  {last}")
                v.sync()
                time.sleep(max(0, 1 / 60 / speed - (time.time() - t0)))
    pos, zaxis = d.xpos[mug], d.xmat[mug].reshape(3, 3)[:, 2]
    on_table = (np.all(np.abs(pos[:2] - TABLE_XY) < TABLE_HALF)
                and abs(pos[2] - TABLE_H - MUG_H / 2) < 0.01 and zaxis[2] > 0.95)
    print(f"mug final pos {np.round(pos, 3)}, upright {zaxis[2]:.2f} -> {'PASS' if on_table else 'FAIL'}: mug on table")
    return on_table


def geometry_demo(video="geometry.mp4"):
    """Geometry check, no planning: all actuators to min, to max, back; then each actuator alone
    strokes 0 -> 55 mm -> back, in EDGES order. Speed limit ignored so the clip stays short."""
    if sys.platform != "win32":
        os.environ.setdefault("MUJOCO_GL", "egl")
    import imageio
    import mujoco
    m = mujoco.MjModel.from_xml_string(build_xml(REST))
    d = mujoco.MjData(m)
    rest = lengths(REST) - L_MIN
    keys = [(0, rest), (1.5, rest), (4, np.zeros(21)), (6, np.zeros(21)), (9, np.full(21, STROKE)),
            (11, np.full(21, STROKE)), (13.5, rest), (14.5, rest)]
    t = keys[-1][0]
    for k in range(21):
        pulse = rest.copy()
        pulse[k] = STROKE if rest[k] < STROKE / 2 else 0.0
        keys += [(t + 0.6, pulse), (t + 1.2, rest)]
        t += 1.2
    times, ctrls = np.array([k[0] for k in keys]), np.array([k[1] for k in keys])
    nodes = [m.body(f"n{i}").id for i in range(N)]
    r = mujoco.Renderer(m, 544, 960)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 0.75, 130, -22
    w, next_frame = imageio.get_writer(video, fps=30), 0.0
    print("0-1.5s rest | 1.5-6s all actuators to 105 mm | 6-11s all to 160 mm | 11-14.5s back to rest")
    while d.time < t + 1:
        d.ctrl[:] = [np.interp(d.time, times, ctrls[:, k]) for k in range(21)]
        mujoco.mj_step(m, d)
        if d.time >= next_frame:
            cam.lookat[:] = d.xpos[nodes].mean(0)
            r.update_scene(d, cam)
            w.append_data(r.render())
            next_frame += 1 / 30
    w.close()
    for k, (i, j) in enumerate(EDGES):
        print(f"  t={14.5 + 1.2 * k:5.1f}s  actuator {k:2d}  node {i}-{j}")
    print(f"wrote {video}")


def view(n_nodes=N):
    """Interactive viewer of the bare robot (training scene). Right panel > Control: one slider per
    actuator (0-55 mm extension). Holds the rest pose until you move a slider."""
    import mujoco
    import mujoco.viewer
    P = beam_pose(n_nodes)
    m = mujoco.MjModel.from_xml_string(build_xml(P, rl=True))
    d = mujoco.MjData(m)
    d.ctrl[:] = [np.linalg.norm(P[j] - P[i]) - L_MIN for i, j in chain_edges(n_nodes)]
    print(f"{n_nodes} nodes, {m.nu} actuators. Control panel sliders a0..a{m.nu - 1} = chain_edges order.")
    mujoco.viewer.launch(m, d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="render headless to this mp4 instead of opening the viewer")
    ap.add_argument("--speed", type=float, default=1.0, help="viewer playback speed")
    ap.add_argument("--geometry", action="store_true", help="geometry check video only (no task)")
    ap.add_argument("--view", action="store_true", help="interactive viewer with actuator sliders")
    ap.add_argument("--nodes", type=int, default=N, help="robot length for --view (actuators = 3*nodes-6)")
    a = ap.parse_args()
    if a.view:
        view(a.nodes)
    elif a.geometry:
        geometry_demo(a.video or "geometry.mp4")
    else:
        run(a.video, a.speed)
