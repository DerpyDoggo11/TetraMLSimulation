"""Branched-truss simulation: any robot made of lead-screw struts meeting at nodes, for GPU training.

    snake-12  tetrahelix chain            12 nodes / 30 actuators
    star-4x2  tetrahedron hub + 4 arms    12 nodes / 30 actuators  (same parts, 4 free arm tips)
    team      K separate copies of either, one shared policy

TRAINING MODEL (here): every node is a point mass (3 slides) and every strut is a position-servoed tendon,
so the 12-node robot has 36 DOF instead of 192 and no loop-closure constraints. Same strut limits, speed,
force cap and total mass as tetrasnake.py. What it leaves out: strut bodies do not physically collide.
Strut/strut and strut/object overlap is only PENALISED. truss_eval.py therefore re-tests every policy in the
calibrated full-body model; trust that number, not the training curve.

MJX ONLY: C MuJoCo's implicitfast ignores damping coupling between separate bodies joined by a tendon, so
stepping this reduced model with mujoco.mj_step gives wrong motion. (The full model is fine in C MuJoCo.)

GRIPPING is a modelled docking connector on each arm tip (switchable magnet / latch): it holds an object
that the tip touches, and lets go above DOCK_N newtons. Real hardware needs that connector, and real objects
need something it can hold. A bare node cannot grip.
"""
import jax
import jax.numpy as jp
import mujoco
import numpy as np
from brax.envs.base import Env, State, Wrapper
from brax.envs.wrappers import training as bw
from mujoco import mjx

import tetrasnake as T

TASKS = ("crawl", "push", "carry")
PHYS_DT = 0.002                     # 0.004 made planted feet creep downhill, truss_train.py --check tests it
CTRL_DT = 0.1                       # struts move 1 mm per control step at 10 mm/s
EP_SECONDS = 40.0
EP_LEN = int(round(EP_SECONDS / CTRL_DT))
KP, KV = 10000.0, 100.0            # 5 N -> 0.5 mm servo error. Stiffer + F_MAX clamp blows up at this timestep
OBJ_HALF, OBJ_MASS = 0.025, 0.08   # 5 cm cube
DOCK_K, DOCK_C, DOCK_N, DOCK_GAP = 800.0, 4.0, 4.0, 0.003
GRIP = (0.25, 1.0)                 # floors vary: friction x this = foot on floor 0.3 (wet, dusty) to 1.2 (rubber on clean floor)
TOL = 0.03                         # success = subject within 3 cm of goal at the END of the episode
R_STRUT = 0.006
FN, FE = 24, 6                     # features per node (3+3+1+3+3+3+3+1+1+3) / per strut (1+1+3+1)


# ---------------- morphologies ----------------
class Robot:
    """nodes P0 (n,3), struts edges (E,2), tips = nodes carrying a docking connector, team[i] = robot id."""

    def __init__(self, name, P0, edges, tips, team=None):
        self.name, self.P0 = name, np.asarray(P0, float)
        self.edges = np.asarray(edges, int)
        self.tips = np.asarray(tips, int)
        self.n = len(self.P0)
        self.team = np.zeros(self.n, int) if team is None else np.asarray(team, int)
        self.k = int(self.team.max()) + 1


def _apex(A, B, C, away, L):
    """Point at distance L from A, B and C, on the side of the face facing away from `away`."""
    u = np.linalg.solve(np.array([2 * (B - A), 2 * (C - A), np.cross(B - A, C - A)]),
                        [B @ B - A @ A, C @ C - A @ A, np.cross(B - A, C - A) @ A])   # circumcentre
    nrm = np.cross(B - A, C - A)
    nrm /= np.linalg.norm(nrm)
    nrm *= -np.sign(nrm @ (away - u)) or 1.0
    return u + nrm * np.sqrt(max(L**2 - (u - A) @ (u - A), 1e-6))


def star(arms=4, seg=2, L=0.13):
    """Tetrahedron hub, point down. Arms 0-2 grow from the sides (legs), arm 3 grows from the top face."""
    r, h = L / np.sqrt(3), L * np.sqrt(2 / 3)
    P = [np.array([r * np.cos(a), r * np.sin(a), h]) for a in np.radians([90, 210, 330])] + [np.zeros(3)]
    edges = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    faces = [(0, 1, 3, 2), (1, 2, 3, 0), (2, 0, 3, 1), (0, 1, 2, 3)][:arms]   # last entry = opposite node
    tips = []
    for a, b, c, opp in faces:
        face, inside = [a, b, c], P[opp]
        for _ in range(seg):
            P.append(_apex(*(P[q] for q in face), inside, L))
            new = len(P) - 1
            edges += [(q, new) for q in face]
            inside, face = P[face[0]], face[1:] + [new]          # drop oldest node -> tetrahelix arm
        tips.append(new)
    P = np.array(P)
    P[:, 2] += T.NODE_R - P[:, 2].min()
    return Robot(f"star-{arms}x{seg}", P, edges, tips)


def snake(n=12):
    return Robot(f"snake-{n}", T.beam_pose(n), T.chain_edges(n), [0, n - 1])


def team(robot, k, gap=0.45):
    P, E, tips, tm = [], [], [], []
    for r in range(k):
        off = np.array([0, (r - (k - 1) / 2) * gap, 0])
        P.append(robot.P0 + off)
        E.append(robot.edges + r * robot.n)
        tips.append(robot.tips + r * robot.n)
        tm += [r] * robot.n
    return Robot(f"{robot.name}-team{k}", np.vstack(P), np.vstack(E), np.concatenate(tips), tm)


def make_robot(spec):
    """'star-4x2', 'snake-12', 'star-4x2-team2' ..."""
    parts = spec.split("-")
    if parts[0] == "star":
        r = star(*map(int, parts[1].split("x")))
    elif parts[0] == "snake":
        r = snake(int(parts[1]))
    else:
        raise ValueError(f"unknown robot {spec!r}; use star-<arms>x<segments>, snake-<nodes>, optional -team<k>")
    return team(r, int(parts[2][4:])) if len(parts) > 2 else r


def node_masses(robot, P):
    """Strut mass (15 g) split between its two nodes so total mass and strut centre of mass are preserved."""
    m = np.full(robot.n, 0.006)
    s = T.SCREW_START
    for i, j in robot.edges:
        L = np.linalg.norm(P[j] - P[i])
        parts = [(0.0005, T.CLEVIS / 2), (0.007, T.CLEVIS + 0.0075), (0.003, T.CLEVIS + 0.02125),
                 (0.001, s + T.SCREW_LEN / 2), (0.003, L - T.L_MIN + s + T.TUBE_LEN / 2), (0.0005, L - 0.004)]
        far = sum(w * x for w, x in parts) / L
        m[i] += 0.015 - far
        m[j] += far
    return m


def reduced_xml(robot, P):
    m = node_masses(robot, P)
    f = T.f
    nodes = "".join(f'''
    <body name="n{i}" pos="{f(P[i])}"><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
      <geom name="n{i}" type="sphere" size="{T.NODE_R}" mass="{m[i]:.6g}" contype="2" conaffinity="0" condim="3" friction="1.2 0.01 0.001"/><site name="s{i}"/></body>'''
                    for i in range(robot.n))
    tend = "".join(f'<spatial name="t{k}"><site site="s{i}"/><site site="s{j}"/></spatial>'
                   for k, (i, j) in enumerate(robot.edges))
    act = "".join(f'<position name="a{k}" tendon="t{k}" kp="{KP}" kv="{KV}" ctrlrange="{T.L_MIN} {T.L_MAX}" '
                  f'forcerange="{-T.F_MAX} {T.F_MAX}"/>' for k in range(len(robot.edges)))
    return f'''<mujoco model="truss">
  <option timestep="{PHYS_DT}" integrator="implicitfast" jacobian="dense" solver="Newton" iterations="6" ls_iterations="10" cone="elliptic" impratio="10"/>
  <default><geom solref="0.01 1"/></default>
  <worldbody><geom name="floor" type="plane" size="5 5 .1" contype="1" conaffinity="3" friction="1 0.01 0.001"/>{nodes}
    <body name="obj" pos="2 2 {OBJ_HALF}"><freejoint/>
      <geom name="obj" type="box" size="{OBJ_HALF} {OBJ_HALF} {OBJ_HALF}" mass="{OBJ_MASS}" contype="1" conaffinity="3" condim="3" friction="0.7 0.01 0.001"/></body>
  </worldbody><tendon>{tend}</tendon><actuator>{act}</actuator></mujoco>'''


# ---------------- shared by training env (xp=jax.numpy) and full-model evaluator (xp=numpy) ----------------
def quat_mat(q, xp):
    w, x, y, z = q[0], q[1], q[2], q[3]
    return xp.stack([xp.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)]),
                     xp.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)]),
                     xp.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])])


def surface(P, op, oR, xp):
    """Nearest point of the cube to each point P, and the gap from node surface to it."""
    q = xp.clip((P - op) @ oR, -OBJ_HALF, OBJ_HALF)
    S = q @ oR.T + op
    return S, xp.sqrt(((P - S) ** 2).sum(-1) + 1e-12) - T.NODE_R


def dock_step(P, V, op, oR, ov, ow, grip, latched, anchor, fmax, xp):
    """Docking connectors at tip positions P (t,3). Returns new latch state, force on tips, force+torque on cube."""
    _, gap = surface(P, op, oR, xp)
    new = (grip > 0) & (gap < DOCK_GAP) & (latched < 0.5)
    anchor = xp.where(new[:, None], (P - op) @ oR, anchor)       # tip centre in cube frame at latch time
    A = anchor @ oR.T + op
    Av = ov + xp.cross(xp.broadcast_to(ow, A.shape), A - op)
    F = -DOCK_K * (P - A) - DOCK_C * (V - Av)
    on = (grip > 0) & (new | (latched > 0.5)) & (DOCK_K * xp.sqrt(((P - A) ** 2).sum(-1) + 1e-12) < fmax)
    F = F * on[:, None]
    return on.astype(P.dtype), anchor, F, -F.sum(0), xp.cross(A - op, -F).sum(0)


class Features:
    """Static graph tables + observation. Every feature is per node or per strut, so weights fit any robot."""

    def __init__(self, robot):
        self.r = robot
        self.EI, self.EJ = robot.edges.T
        self.is_tip = np.zeros(robot.n)
        self.is_tip[robot.tips] = 1
        M = (robot.team[None] == np.arange(robot.k)[:, None]).astype(np.float32)
        self.M = M / M.sum(1, keepdims=True)                     # (k, n) mean over each robot's nodes
        tips = robot.team[robot.tips]
        self.tip_mask = tips[None] == np.arange(robot.k)[:, None]   # (k, t)

    def subject(self, P, op, task, xp):
        """What has to reach the goal: robot centroid (crawl) or object (push, carry)."""
        return xp.where(task == 0, P.mean(0), op)

    def obs(self, P, V, ctrl, op, oR, latched, goal, task, prev, xp):
        r = self.r
        L = xp.sqrt(((P[self.EJ] - P[self.EI]) ** 2).sum(-1))
        cen = (self.M @ P)[r.team]
        S, _ = surface(P, op, oR, xp)
        uses = xp.where(task == 0, 0.0, 1.0)
        lat = xp.zeros(r.n)
        lat = lat.at[r.tips].set(latched) if xp is jp else _put(lat, r.tips, latched)
        ones = xp.ones((r.n, 1))
        to_goal = xp.clip(5 * (goal - self.subject(P, op, task, xp)), -5, 5)
        hot = xp.stack([xp.where(task == k, 1.0, 0.0) for k in range(len(TASKS))])
        node = xp.concatenate([
            10 * (P - cen), xp.clip(10 * V, -5, 5), 10 * P[:, 2:3], ones * to_goal,
            xp.clip(5 * (op - P), -5, 5) * uses, xp.clip(20 * (S - P), -5, 5) * uses,
            xp.clip(5 * (goal - P), -5, 5), self.is_tip[:, None] * ones, lat[:, None], ones * hot], 1)
        mid = (T.L_MIN + T.L_MAX) / 2
        edge = xp.concatenate([((L - mid) / (T.STROKE / 2))[:, None], ((ctrl - mid) / (T.STROKE / 2))[:, None],
                               (P[self.EJ] - P[self.EI]) / L[:, None], prev[:len(self.EI), None]], 1)
        return xp.concatenate([node.ravel(), edge.ravel()])


def _put(a, i, v):
    a[i] = v
    return a


def seg_dist(p1, q1, p2, q2, xp):
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = (d1 * d1).sum(-1), (d2 * d2).sum(-1), (d2 * r).sum(-1)
    b, c = (d1 * d2).sum(-1), (d1 * r).sum(-1)
    s = xp.clip((b * f - c * e) / xp.maximum(a * e - b * b, 1e-9), 0, 1)
    t = xp.clip((b * s + f) / e, 0, 1)
    s = xp.clip((b * t - c) / a, 0, 1)
    return xp.sqrt((((p1 + s[..., None] * d1) - (p2 + t[..., None] * d2)) ** 2).sum(-1) + 1e-12)


class Overlap:
    """Strut/strut and strut/cube penetration depth (m), which the reduced physics does not prevent."""

    def __init__(self, robot):
        E = robot.edges
        pairs = [(a, b) for a in range(len(E)) for b in range(a + 1, len(E)) if not set(E[a]) & set(E[b])]
        self.a, self.b = np.array(pairs).T
        self.E = E
        self.ts = np.linspace(0.1, 0.9, 7)[None, :, None]

    def struts(self, P, xp):
        i, j = self.E.T
        d = seg_dist(P[i[self.a]], P[j[self.a]], P[i[self.b]], P[j[self.b]], xp)
        return xp.maximum(2 * R_STRUT - d, 0)

    def cube(self, P, op, oR, xp):
        i, j = self.E.T
        S = (P[i][:, None] + self.ts * (P[j] - P[i])[:, None]).reshape(-1, 3)
        q = xp.abs((S - op) @ oR)
        return xp.maximum(OBJ_HALF + 0.004 - q.max(-1), 0)


# ---------------- environment ----------------
class TrussEnv(Env):
    """Action in [-1,1]: strut speeds (x 10 mm/s), then one dock command per tip (>0 = hold)."""

    def __init__(self, robot, tasks=TASKS, level=(0.0, 0.3), rest=None):
        self.r, self.feat, self.over = robot, Features(robot), Overlap(robot)
        self.task_ids = jp.array([TASKS.index(t) for t in tasks])
        self.level = level
        self.nE, self.nT = len(robot.edges), len(robot.tips)
        P = robot.P0 if rest is None else rest
        self.P_xml = np.asarray(P)
        self.mj = mujoco.MjModel.from_xml_string(reduced_xml(robot, P))
        self.sys = mjx.put_model(self.mj)
        self.nodes = np.array([self.mj.body(f"n{i}").id for i in range(robot.n)])
        self.obj = self.mj.body("obj").id
        self.sub = int(round(CTRL_DT / PHYS_DT))
        self.nq = 3 * robot.n
        self.d0 = mjx.put_data(self.mj, mujoco.MjData(self.mj))
        if rest is None:                                         # let the robot settle on the floor once
            self.P_rest = self._settle()
        else:
            self.P_rest = np.asarray(rest)
        self.ctrl0 = jp.asarray(np.linalg.norm(self.P_rest[robot.edges[:, 1]] - self.P_rest[robot.edges[:, 0]], axis=1))
        self.cen0 = self.P_rest.mean(0)
        self.ext = float(np.linalg.norm((self.P_rest - self.cen0)[:, :2], axis=1).max())

    def _settle(self, seconds=4.0):
        L0 = np.clip(np.linalg.norm(self.P_xml[self.r.edges[:, 1]] - self.P_xml[self.r.edges[:, 0]], axis=1),
                     T.L_MIN + 0.003, T.L_MAX - 0.003)
        d = self.d0.replace(ctrl=jp.asarray(L0, jp.float32))
        run = jax.jit(lambda d: jax.lax.fori_loop(0, int(seconds / PHYS_DT), lambda _, x: mjx.step(self.sys, x), d))
        d = run(d)
        P, _, op, *_ = self.unpack(d)
        assert np.isfinite(np.asarray(P)).all(), "robot blew up while settling"
        return np.asarray(P, float)

    def unpack(self, d):
        n = self.nq
        P = jp.asarray(self.P_xml, jp.float32) + d.qpos[:n].reshape(-1, 3)
        q = d.qpos[n + 3:n + 7]
        oR = quat_mat(q / jp.maximum(jp.linalg.norm(q), 1e-6), jp)
        return P, d.qvel[:n].reshape(-1, 3), d.qpos[n:n + 3], oR, d.qvel[n:n + 3], oR @ d.qvel[n + 3:n + 6]

    observation_size = property(lambda s: s.r.n * FN + s.nE * FE)
    action_size = property(lambda s: s.nE + s.nT)
    backend = property(lambda s: "mjx")

    def reset(self, rng):
        lvl = jax.random.uniform(jax.random.fold_in(rng, 9), (), minval=self.level[0], maxval=self.level[1])
        return self.reset_at(rng, lvl)

    def reset_at(self, rng, level):
        """No mjx.forward needed: everything the policy sees is read from qpos/qvel."""
        rng, k = jax.random.split(rng)
        u = jax.random.uniform(k, (9,))
        task = self.task_ids[jp.minimum((u[0] * len(self.task_ids)).astype(int), len(self.task_ids) - 1)]
        a1, a2 = 2 * jp.pi * u[1], 2 * jp.pi * u[2]
        ring = lambda a, r: jp.stack([r * jp.cos(a), r * jp.sin(a), 0.0])
        cen = jp.asarray(self.cen0, jp.float32)
        op = jp.where(task == 0, jp.array([3.0, 3.0, OBJ_HALF]),
                      (cen + ring(a1, self.ext + 0.05 + 0.08 * level * u[3])) * jp.array([1., 1., 0.])
                      + jp.array([0., 0., OBJ_HALF]))
        near = 0.3 + 0.7 * u[4]                                  # goal distance grows with curriculum level
        goal = jp.stack([cen + ring(a2, near * (0.10 + 0.50 * level)),
                         op + ring(a2, near * (0.06 + 0.24 * level)),
                         op + ring(a2, near * (0.03 + 0.17 * level)) + jp.array([0., 0., 0.04 + 0.06 * level])])[task]
        yaw = jp.pi * u[5]
        qpos = jp.concatenate([jp.asarray((self.P_rest - self.P_xml).ravel(), jp.float32), op,
                               jp.stack([jp.cos(yaw / 2), 0., 0., jp.sin(yaw / 2)])])
        d = self.d0.replace(qpos=qpos, qvel=jp.zeros_like(self.d0.qvel), ctrl=self.ctrl0)
        P, V, op, oR, *_ = self.unpack(d)
        z = jp.zeros(())
        info = {"goal": goal, "task": task, "level": level, "ctrl": self.ctrl0, "prev": jp.zeros(self.action_size),
                "latched": jp.zeros(self.nT), "anchor": jp.zeros((self.nT, 3)), "t": z, "rng": rng,
                "dock_n": DOCK_N * (0.6 + 0.8 * u[6]), "speed": 0.8 + 0.4 * u[7]}
        metrics = {f"{m}_{t}": z for m in ("win", "end", "miss") for t in TASKS}
        metrics.update(overlap=z, blowup=z)
        obs = self.feat.obs(P, V, self.ctrl0, op, oR, info["latched"], goal, task, info["prev"], jp)
        return State(d, obs, z, z, metrics, info)

    def _dist(self, P, op, info):
        """(distance subject->goal, mean over robots of nearest-tip gap to object)."""
        sub = self.feat.subject(P, op, info["task"], jp)
        return jp.linalg.norm(sub - info["goal"])

    def _approach(self, P, op, oR):
        _, gap = surface(P[self.r.tips], op, oR, jp)
        return jp.where(self.feat.tip_mask, gap[None], 9.0).min(1).mean()

    def step(self, state, action):
        info, d = state.info, state.pipeline_state
        r, tips, nE = self.r, self.r.tips, self.nE
        P0, _, op0, oR0, *_ = self.unpack(d)
        ctrl = jp.clip(info["ctrl"] + action[:nE] * T.MAX_SPEED * info["speed"] * CTRL_DT, T.L_MIN, T.L_MAX)
        grip = action[nE:]
        c0 = info["ctrl"]

        def sub(i, c):
            d, lat, anc = c
            d = d.replace(ctrl=c0 + (ctrl - c0) * (i + 1) / self.sub)     # constant screw speed, no 1 mm jumps
            P, V, op, oR, ov, ow = self.unpack(d)
            lat, anc, Ft, Fo, To = dock_step(P[tips], V[tips], op, oR, ov, ow, grip, lat, anc, info["dock_n"], jp)
            x = jp.zeros_like(d.xfrc_applied).at[self.nodes[tips], :3].set(Ft)
            x = x.at[self.obj].set(jp.concatenate([Fo, To]))
            return mjx.step(self.sys, d.replace(xfrc_applied=x)), lat, anc

        d, lat, anc = jax.lax.fori_loop(0, self.sub, sub, (d, info["latched"], info["anchor"]))
        P, V, op, oR, *_ = self.unpack(d)
        task, uses = info["task"], jp.where(info["task"] == 0, 0.0, 1.0)
        bad = ~jp.isfinite(d.qpos).all() | ~jp.isfinite(d.qvel).all() | (P[:, 2].max() > 0.8) \
            | (jp.abs(V).max() > 3.0)
        dist0, dist = self._dist(P0, op0, info), self._dist(P, op, info)
        app0, app = self._approach(P0, op0, oR0), self._approach(P, op, oR)
        ov_s = self.over.struts(P, jp).sum()
        ov_o = self.over.cube(P, op, oR, jp).sum() * uses
        rew = (60 * (dist0 - dist) + 30 * uses * (app0 - app)
               + 0.3 * jp.exp(-(dist / TOL) ** 2)
               + 0.02 * (task == 2) * lat.max()
               - 0.01 * (action[:nE] ** 2).mean() - 0.02 * ((action - info["prev"]) ** 2).mean()
               - 5 * jp.minimum(ov_s, 0.05) - 5 * jp.minimum(ov_o, 0.05))
        rew = jp.where(bad, -2.0, jp.nan_to_num(rew))
        t = info["t"] + 1
        last = (t >= EP_LEN) | bad
        win = last & ~bad & (dist < TOL)
        metrics = {}
        for k, name in enumerate(TASKS):
            here = last & (task == k)
            metrics[f"win_{name}"] = (win & here).astype(jp.float32)
            metrics[f"end_{name}"] = here.astype(jp.float32)
            metrics[f"miss_{name}"] = jp.where(here, jp.minimum(jp.nan_to_num(dist, nan=1.0), 1.0), 0.0)
        metrics.update(overlap=jp.nan_to_num(ov_s + ov_o) / EP_LEN, blowup=bad.astype(jp.float32))
        obs = jp.nan_to_num(self.feat.obs(P, V, ctrl, op, oR, lat, info["goal"], task, action, jp))
        info = {**info, "ctrl": ctrl, "prev": action, "latched": lat, "anchor": anc, "t": t}
        return state.replace(pipeline_state=d, obs=obs, reward=rew, done=bad.astype(jp.float32),
                             metrics={**state.metrics, **metrics}, info=info)


class ResampleReset(Wrapper):
    """On episode end draw a NEW task/goal/object (brax's own auto-reset replays the first one forever and keeps
    stale strut commands). Success makes that robot's next goal harder, failure easier."""

    def __init__(self, env, adapt):
        super().__init__(env)
        self.adapt = adapt

    def step(self, state, action):
        info = dict(state.info)
        info["steps"] = jp.where(state.done, 0.0, info["steps"])
        s = self.env.step(state.replace(done=jp.zeros_like(state.done), info=info), action)
        split = jax.vmap(lambda k: jax.random.split(k))(s.info["rng"])
        fresh = self.env.reset(split[:, 0])
        done = s.done.astype(bool)
        pick = lambda a, b: jp.where(done.reshape((-1,) + (1,) * (b.ndim - 1)), a, b)
        info = dict(s.info)
        level = info["level"]
        for k in fresh.info:
            if k not in ("steps", "truncation", "level", "rng"):
                info[k] = pick(fresh.info[k], info[k])
        info["rng"] = pick(split[:, 1], info["rng"])
        if self.adapt:
            win = sum(s.metrics[f"win_{t}"] for t in TASKS)
            info["level"] = jp.where(done, jp.clip(level + jp.where(win > 0, 0.05, -0.02), 0, 1), level)
        return s.replace(pipeline_state=jax.tree.map(pick, fresh.pipeline_state, s.pipeline_state),
                         obs=pick(fresh.obs, s.obs), info=info)


def randomize(sys, rng):
    """Per-robot floor/foot friction, cube mass, strut stiffness."""
    @jax.vmap
    def draw(k):
        u = jax.random.uniform(k, (3,))
        return GRIP[0] + (GRIP[1] - GRIP[0]) * u[0], 0.5 + 1.0 * u[1], 0.6 + 0.8 * u[2]

    fr, om, ks = draw(rng)
    n, obj = rng.shape[0], sys.nbody - 1
    tile = lambda x: jp.broadcast_to(x, (n, *x.shape))
    new = dict(geom_friction=tile(sys.geom_friction).at[:, :, 0].multiply(fr[:, None]),
               body_mass=tile(sys.body_mass).at[:, obj].multiply(om),
               body_inertia=tile(sys.body_inertia).at[:, obj].multiply(om[:, None]),
               actuator_gainprm=tile(sys.actuator_gainprm).at[:, :, 0].multiply(ks[:, None]),
               actuator_biasprm=tile(sys.actuator_biasprm).at[:, :, 1].multiply(ks[:, None]))
    axes = jax.tree.map(lambda x: None, sys).replace(**{k: 0 for k in new})
    return sys.replace(**new), axes


def wrap(env, episode_length=EP_LEN, action_repeat=1, randomization_fn=None, adapt=True):
    env = bw.VmapWrapper(env) if randomization_fn is None else bw.DomainRandomizationVmapWrapper(env, randomization_fn)
    return ResampleReset(bw.EpisodeWrapper(env, episode_length, action_repeat), adapt)
