#!/usr/bin/env python3
"""Re-test trained truss policies in the calibrated FULL-BODY model (tetrasnake.build_xml: motor, gearbox, screw
and tube of every strut collide with floor and cube) and compare robots. Full model runs on CPU cores (~20 s per
episode per core); the training-physics column needs a GPU and is skipped without one.

    python truss_eval.py runs/star runs/snake --episodes 48        # table + go/no-go -> runs/truss_report.json
    python truss_eval.py runs/star --video runs/star/demo.mp4      # one episode per task

Success = subject within 3 cm of the goal when the 40 s episode ENDS. Goals are at full difficulty.
Every episode gets its own floor, spread evenly over truss_sim.GRIP, so the score is an average over floors.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import re

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np

import tetrasnake as T

DT = 0.002
FLOORS = ("slippery", "medium", "grippy")      # equal thirds of truss_sim.GRIP


def full_xml(robot, P, S, rolling=False):
    """tetrasnake's calibrated bodies on an arbitrary graph, mug + table swapped for the training cube.
    Stock feet are balls on ball joints, so they roll like casters and the body slowly turns. Default here:
    feet cannot roll (rubber foot fixed to a hub), which is what the training model assumes and hardware needs."""
    saved = T.chain_edges
    T.chain_edges = lambda n: [tuple(map(int, e)) for e in robot.edges]
    try:
        xml = T.build_xml(np.asarray(P))
    finally:
        T.chain_edges = saved
    xml, a = re.subn(r'<geom name="table".*?/>', "", xml, flags=re.S)
    cube = (f'<body name="obj" pos="2 2 {S.OBJ_HALF}"><freejoint/><geom name="obj" type="box" size="{S.OBJ_HALF} {S.OBJ_HALF} {S.OBJ_HALF}" '
            f'mass="{S.OBJ_MASS}" rgba="0.92 0.6 0.35 1" contype="1" conaffinity="3" condim="4" friction="0.7 0.01 0.001"/></body>')
    xml, b = re.subn(r'<body name="mug".*?</body>', cube, xml, flags=re.S)
    xml, c = re.subn(r'timestep="0.001"', f'timestep="{DT}"', xml)
    # MuJoCo's default contact lets these feet slide down slopes they must hold on (pyramidal cone) and sink 6 mm into
    # the floor (contact stiffness follows the 6 g hub, which carries 30 times that). test_slope checks both.
    xml, e = re.subn(r"<option ", '<option cone="elliptic" impratio="10" ', xml)
    xml, g = re.subn('<default>', '<default><geom solref="0.004 1"/>', xml)
    if not rolling:
        xml, k = re.subn(r'condim="3" friction="1.2 0.01 0.001"', 'condim="6" friction="1.2 0.01 0.012"', xml)
        assert k == robot.n, "tetrasnake foot contact changed; update full_xml"
    assert a == b == c == e == g == 1, "tetrasnake.build_xml changed; update full_xml"
    return xml


def test_slope():
    """Feet must hold on a slope below the friction angle and slide above it. python truss_eval.py --check"""
    import mujoco

    import truss_sim as S
    for spec in ("star-4x2", "snake-12"):
        r = S.make_robot(spec)
        for mu, deg, holds in ((1.2, 20, True), (0.3, 10, True), (0.3, 25, False)):
            m = mujoco.MjModel.from_xml_string(full_xml(r, r.P0, S))
            m.geom_friction[:, 0] *= mu / 1.2
            d = mujoco.MjData(m)
            d.ctrl[:] = np.linalg.norm(r.P0[r.edges[:, 1]] - r.P0[r.edges[:, 0]], axis=1) - T.L_MIN
            mujoco.mj_step(m, d, int(1 / DT))
            x, sink = d.body("n0").xpos[0], 1000 * (T.NODE_R - min(d.body(f"n{i}").xpos[2] for i in range(r.n)))
            m.opt.gravity[:] = 9.81 * np.array([math.sin(math.radians(deg)), 0, -math.cos(math.radians(deg))])
            mujoco.mj_step(m, d, int(1 / DT))
            cm = 100 * (d.body("n0").xpos[0] - x)
            print(f"{spec}: friction {mu}, slope {deg} deg, moved {cm:.1f} cm, feet sink {sink:.1f} mm")
            assert (cm < 1) == holds and sink < 1, "foot contact is wrong"
    print("SLOPE CHECK OK")


_W = {}


def _init(run, rest, rolling=False):
    import jax
    import mujoco

    import truss_net as N
    import truss_sim as S
    from brax.io import model as brax_model
    meta = json.load(open(os.path.join(run, "meta.json")))
    r = S.make_robot(meta["robot"])
    env = S.TrussEnv(r, tuple(meta["tasks"]), level=(1.0, 1.0), rest=rest)
    par = brax_model.load_params(os.path.join(run, "policy_latest.params"))[1].policy
    net = N.factory(r)(env.observation_size, env.action_size).policy_network
    act = jax.jit(lambda o: jax.numpy.tanh(net.apply(None, par, o[None])[0, :env.action_size]))
    m = mujoco.MjModel.from_xml_string(full_xml(r, rest, S, rolling))
    _W.update(S=S, r=r, env=env, act=act, m=m, mujoco=mujoco, jax=jax, mu=m.geom_friction[:, 0].copy())


def episode(job, frame=None):
    """One full-model rollout. Returns dict(task, floor, miss, ok, overlap, broke). Same seed = same goal and floor."""
    seed, task = job
    S, r, env, m, mujoco, jax = (_W[k] for k in ("S", "r", "env", "m", "mujoco", "jax"))
    env.task_ids = jax.numpy.array([S.TASKS.index(task)])
    s0 = env.reset_at(jax.random.PRNGKey(seed), jax.numpy.float32(1.0))
    goal, tid = np.asarray(s0.info["goal"], float), S.TASKS.index(task)
    u = (seed + 0.5) * 0.6180339887 % 1                             # golden ratio: any run of seeds covers the range evenly
    m.geom_friction[:, 0] = _W["mu"] * (S.GRIP[0] + (S.GRIP[1] - S.GRIP[0]) * u)
    floor = FLOORS[int(3 * u)]
    d = mujoco.MjData(m)
    nodes = [m.body(f"n{i}").id for i in range(r.n)]
    vadr = np.array([m.jnt_dofadr[m.body_jntadr[b]] for b in nodes])
    obj = m.body("obj").id
    oq, ov = m.jnt_qposadr[m.body_jntadr[obj]], m.jnt_dofadr[m.body_jntadr[obj]]
    d.qpos[oq:oq + 7] = np.asarray(s0.pipeline_state.qpos[env.nq:env.nq + 7])
    ctrl = np.asarray(env.ctrl0, float)
    d.ctrl[:] = ctrl - T.L_MIN
    mujoco.mj_forward(m, d)
    lat, anc, prev = np.zeros(env.nT), np.zeros((env.nT, 3)), np.zeros(env.action_size)
    tips, sub = r.tips, int(round(S.CTRL_DT / DT))
    worst = 0.0

    def state():
        return (d.xpos[nodes], d.qvel[vadr[:, None] + np.arange(3)], d.xpos[obj].copy(), d.xmat[obj].reshape(3, 3).copy())

    for k in range(S.EP_LEN):
        P, V, op, oR = state()
        o = env.feat.obs(P, V, ctrl, op, oR, lat, goal, tid, prev, np)
        a = np.asarray(_W["act"](np.nan_to_num(o).astype(np.float32)), float)
        new = np.clip(ctrl + a[:env.nE] * T.MAX_SPEED * S.CTRL_DT, T.L_MIN, T.L_MAX)
        for i in range(sub):
            P, V, op, oR = state()
            w = oR @ d.qvel[ov + 3:ov + 6]
            lat, anc, Ft, Fo, To = S.dock_step(P[tips], V[tips], op, oR, d.qvel[ov:ov + 3], w, a[env.nE:], lat, anc, S.DOCK_N, np)
            d.xfrc_applied[np.array(nodes)[tips], :3] = Ft
            d.xfrc_applied[obj] = [*Fo, *To]
            d.ctrl[:] = ctrl + (new - ctrl) * (i + 1) / sub - T.L_MIN
            mujoco.mj_step(m, d)
        ctrl, prev = new, a
        P = d.xpos[nodes]
        if not np.isfinite(d.qpos).all() or d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
            return dict(task=task, floor=floor, miss=1.0, ok=False, overlap=worst, broke=True)
        worst = max(worst, float(env.over.struts(P, np).max()))
        if frame:
            frame(d, goal, k, task)
    P, _, op, _ = state()
    miss = float(np.linalg.norm(env.feat.subject(P, op, tid, np) - goal))
    return dict(task=task, floor=floor, miss=miss, ok=miss < S.TOL, overlap=worst, broke=False)


def wilson(k, n, z=1.96):
    p, den = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / den, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0, mid - half), min(1, mid + half)


def reduced(run, episodes):
    """Same policy, full-difficulty goals, floors spread over S.GRIP, in the training physics (nominal mass, stiffness)."""
    import jax
    import jax.numpy as jp
    S, env, act = _W["S"], _W["env"], _W["act"]
    from truss_sim import EP_LEN, TASKS
    sys, grip = env.sys, jp.linspace(*S.GRIP, episodes)

    def step(g, s, a):
        env.sys = sys.replace(geom_friction=sys.geom_friction.at[:, 0].multiply(g))
        try:
            return env.step(s, a)
        finally:
            env.sys = sys
    env.task_ids = jp.array([TASKS.index(t) for t in json.load(open(os.path.join(run, "meta.json")))["tasks"]])
    st = jax.jit(jax.vmap(lambda k: env.reset_at(k, 1.0)))(jax.random.split(jax.random.PRNGKey(7), episodes))

    def f(s, _):
        n = jax.vmap(step)(grip, s, jax.vmap(act)(s.obs))
        return n, {k: v for k, v in n.metrics.items() if k[:3] in ("win", "end")}
    _, m = jax.jit(lambda s: jax.lax.scan(f, s, None, EP_LEN))(st)
    return {t: float(m[f"win_{t}"].sum() / max(float(m[f"end_{t}"].sum()), 1)) for t in TASKS}


def cpu_workers():
    """Environment for spawned workers: CPU JAX, one thread each. The parent keeps its GPU."""
    import jax
    jax.devices()                                                    # parent picks its device before the switch
    os.environ.update(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      NPROC="4",      # XLA threads per worker; default is every core of the HOST, which hits the container limit
                      XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")


def rest_of(run):
    import truss_sim as S
    r = S.make_robot(json.load(open(os.path.join(run, "meta.json")))["robot"])
    return S.TrussEnv(r).P_rest


def video(run, path, rolling, seed=0):
    import imageio
    import mujoco
    _init(run, rest_of(run), rolling)
    ids = [_W["m"].body(f"n{i}").id for i in range(_W["r"].n)]
    m = _W["m"]
    m.vis.global_.offwidth, m.vis.global_.offheight = 960, 544
    ren = mujoco.Renderer(m, 544, 960)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 1.1, 130, -25
    out = imageio.get_writer(path, fps=30, codec="libx264", output_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"])

    def frame(d, goal, k, task):                                    # 10 Hz control -> 3x real time
        cam.lookat[:] = [*(0.5 * (d.xpos[ids, :2].mean(0) + goal[:2])), 0.08]
        ren.update_scene(d, cam)
        g = ren.scene.geoms[ren.scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.03, 0, 0]), goal, np.eye(3).ravel(),
                            np.array([0.4, 0.85, 0.5, 0.45], np.float32))
        ren.scene.ngeom += 1
        out.append_data(ren.render())

    for t in json.load(open(os.path.join(run, "meta.json")))["tasks"]:
        print(t, episode((seed, t), frame))
    out.close()
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--check", action="store_true", help="test the foot contact, no policy needed")
    ap.add_argument("--episodes", type=int, default=48, help="per task, per robot, full model")
    ap.add_argument("--workers", type=int, default=min(8, max(1, (os.cpu_count() or 2) - 1)),
                    help="os.cpu_count() reports the whole host on vast.ai, so the default is capped")
    ap.add_argument("--video")
    ap.add_argument("--rolling-feet", action="store_true", help="harsher: stock tetrasnake feet that roll like casters")
    ap.add_argument("--out", default="runs/truss_report.json")
    a = ap.parse_args()
    if a.check:
        return test_slope()
    if a.video:
        return video(a.runs[0], a.video, a.rolling_feet)
    import jax
    gpu = jax.devices()[0].platform == "gpu"
    cpu_workers()
    rep = {}
    for run in a.runs:
        meta = json.load(open(os.path.join(run, "meta.json")))
        rest = rest_of(run)
        jobs = [(1000 + s, t) for t in meta["tasks"] for s in range(a.episodes)]
        with mp.get_context("spawn").Pool(a.workers, _init, (run, rest, a.rolling_feet)) as pool:
            res = pool.map(episode, jobs, chunksize=1)
        easy = {}
        if gpu:
            _init(run, rest)
            easy = reduced(run, 128 * len(meta["tasks"]))
        rep[run] = {"robot": meta["robot"], "tasks": {}}
        print(f"\n{run}  ({meta['robot']}, {meta['actuators']} actuators)")
        print(f"  {'task':6s} {'full model success':>26s} {'median miss':>12s} {'training model':>15s} {" ".join(f'{x:>9s}' for x in FLOORS)} {'overlap':>9s} {'broke':>6s}")
        for t in meta["tasks"]:
            rs = [x for x in res if x["task"] == t]
            k, n = sum(x["ok"] for x in rs), len(rs)
            lo, hi = wilson(k, n)
            on = {f: [x["ok"] for x in rs if x["floor"] == f] for f in FLOORS}
            on = {f: sum(v) / len(v) if v else None for f, v in on.items()}
            row = dict(success=k / n, ci=[lo, hi], n=n, median_miss_cm=100 * float(np.median([x["miss"] for x in rs])),
                       training_model_success=easy.get(t), success_by_floor=on,
                       max_overlap_mm=1000 * float(np.median([x["overlap"] for x in rs])),
                       broke=sum(x["broke"] for x in rs))
            rep[run]["tasks"][t] = row
            print(f"  {t:6s} {k:3d}/{n:<3d} {k / n:4.0%} [{lo:4.0%}-{hi:4.0%}] {row['median_miss_cm']:9.1f} cm "
                  f"{(format(easy[t], '.0%') if easy else 'no GPU'):>14s} "
                  f"{' '.join(('-' if v is None else format(v, '.0%')).rjust(9) for v in on.values())} {row['max_overlap_mm']:6.1f} mm {row['broke']:6d}")
            if easy and easy[t] - k / n > 0.25:
                print("         ^ works in training physics but not in full physics: not real yet")
            if row["max_overlap_mm"] > 3:
                print("         ^ struts pass through each other: motion not buildable, raise the overlap penalty")
    if len(a.runs) == 2:
        A, B = (rep[x]["tasks"] for x in a.runs)
        verdict = {}
        print(f"\n{a.runs[0]} vs {a.runs[1]}:")
        for t in A:
            if t in B:
                verdict[t] = "first" if A[t]["ci"][0] > B[t]["ci"][1] else "second" if B[t]["ci"][0] > A[t]["ci"][1] else "no clear winner"
                print(f"  {t:6s} {verdict[t]}")
        rep["verdict"] = verdict
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(rep, open(a.out, "w"), indent=2)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
