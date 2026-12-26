#!/usr/bin/env python3
"""Train one graph policy for a branched truss (MJX physics + Brax PPO).

    python truss_train.py --check                                       # physics + docking + tiny training run (CPU ok)
    python truss_train.py --bench --robot star-4x2                      # steps/s on this GPU -> time and cost
    python truss_train.py --robot star-4x2 --steps 150000000 --out runs/star
    python truss_train.py --robot star-4x2-team2 --init runs/star/policy_latest.params --out runs/team   # grow the robot
Re-running with the same --out resumes from its last checkpoint (weights; optimizer state restarts).
"""
import argparse
import csv
import functools
import json
import os
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.90")

import jax
import jax.numpy as jp
import numpy as np
from mujoco import mjx
from brax.io import model as brax_model
from brax.training.agents.ppo import train as ppo

import truss_net as N
import truss_sim as S


class TimeUp(Exception):
    pass


MAX_BATCH = 512       # learning-step memory grows with this: 2048 needed 51 GB, 512 about a quarter; a 4090 has 24 GB


def save_json(path, obj):
    with open(path + ".tmp", "w") as fh:
        json.dump(obj, fh, indent=2)
    os.replace(path + ".tmp", path)


def train(robot, tasks, steps, envs, out, init=None, max_hours=None, evals=30, eval_envs=128, batch=None,
          minibatches=16, unroll=20):
    os.makedirs(out, exist_ok=True)
    latest = os.path.join(out, "policy_latest.params")
    if init is None and os.path.exists(latest):
        init = latest
    r = S.make_robot(robot)
    env = S.TrussEnv(r, tasks, level=(0.0, 1.0) if init else (0.0, 0.3))      # resumed policies start on mixed difficulty
    ev = S.TrussEnv(r, tasks, level=(1.0, 1.0), rest=env.P_rest)              # always scored at FULL difficulty
    save_json(os.path.join(out, "meta.json"), {"robot": robot, "tasks": list(tasks), "nodes": r.n,
                                               "actuators": env.nE, "docks": env.nT, "envs": envs})
    print(f"{robot}: {r.n} nodes, {env.nE} actuators, {env.nT} docks, tasks {','.join(tasks)}, {envs} envs"
          + (f", warm start {init}" if init else ""), flush=True)
    path = os.path.join(out, "progress.csv")
    base, new = 0, not os.path.exists(path)
    if not new:
        rows = list(csv.DictReader(open(path)))
        base = int(rows[-1]["steps"]) if rows else 0
    log = open(path, "a", newline="")
    w = csv.writer(log)
    if new:
        w.writerow(["steps", "minutes", "reward", *(f"{m}_{t}" for t in S.TASKS for m in ("success", "miss_cm")),
                    "overlap_mm", "blowup"])
    t0, late = time.time(), False

    def progress(n, m):
        nonlocal late
        g = lambda k: float(m.get(f"eval/episode_{k}", np.nan))
        cells, txt = [], []
        for t in S.TASKS:
            c = g(f"end_{t}")
            cells += [f"{g(f'win_{t}') / c:.3f}", f"{100 * g(f'miss_{t}') / c:.1f}"] if c > 0 else ["", ""]
            if c > 0:
                txt.append(f"{t} {g(f'win_{t}') / c:4.0%} (miss {100 * g(f'miss_{t}') / c:.0f} cm)")
        mins = (time.time() - t0) / 60
        w.writerow([base + n, f"{mins:.1f}", f"{g('reward'):.2f}", *cells, f"{1000 * g('overlap'):.2f}", f"{g('blowup'):.3f}"])
        log.flush()
        print(f"{base + n:>12,d} steps {mins:6.1f} min  reward {g('reward'):7.2f}  {'  '.join(txt)}  "
              f"overlap {1000 * g('overlap'):.1f} mm  blowup {g('blowup'):.1%}", flush=True)
        late = bool(max_hours) and mins > 60 * max_hours

    def save(step, make_policy, params):                 # (normalizer, PPONetworkParams)
        brax_model.save_params(latest + ".tmp", params)
        os.replace(latest + ".tmp", latest)
        if late:                                         # brax calls progress first: stop only once this policy is saved
            raise TimeUp

    make = N.factory(r, warm=brax_model.load_params(init) if init else None)
    batch = batch or min(max(envs // 2, 1), MAX_BATCH)
    assert batch * minibatches % envs == 0, "envs must divide batch * minibatches"
    try:
        ppo.train(environment=env, eval_env=ev, num_timesteps=steps, num_evals=evals, num_eval_envs=eval_envs,
                  episode_length=S.EP_LEN, normalize_observations=False, reward_scaling=1.0, action_repeat=1,
                  unroll_length=unroll, num_minibatches=minibatches, num_updates_per_batch=4, discounting=0.985,
                  learning_rate=3e-4, entropy_cost=3e-3, max_grad_norm=1.0, num_envs=envs, batch_size=batch, seed=base % 9973,
                  network_factory=make, randomization_fn=S.randomize, wrap_env_fn=functools.partial(wrap_any, ev),
                  progress_fn=progress, policy_params_fn=save)
        why = "finished"
    except TimeUp:
        why = f"stopped at --max-hours {max_hours}"
    log.close()
    print(f"{why}. Policy: {latest}\nNext: python truss_eval.py {out}", flush=True)


def wrap_any(eval_env, env, **kw):
    return S.wrap(env, adapt=env is not eval_env, **kw)       # no curriculum on the eval env


def bench(robot, sizes, steps):
    """Raw physics + policy throughput. PPO updates and evals add overhead, so budget ~1.4x."""
    r = S.make_robot(robot)
    env = S.TrussEnv(r)
    nets = N.factory(r)(env.observation_size, env.action_size)
    par, best = nets.policy_network.init(jax.random.PRNGKey(0)), (0, 0)
    for B in sizes:
        try:
            st = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(0), B))

            @jax.jit
            def roll(st):
                def f(s, _):
                    a = jp.tanh(nets.policy_network.apply(None, par, s.obs)[:, :env.action_size])
                    return jax.vmap(env.step)(s, a), None
                return jax.lax.scan(f, st, None, 20)[0]

            st = jax.block_until_ready(roll(st))
            t = time.time()
            jax.block_until_ready(roll(st))
            sps = 20 * B / (time.time() - t)
        except Exception as e:                                    # out of memory -> stop growing
            print(f"{B:6d} envs: failed ({type(e).__name__})")
            break
        print(f"{B:6d} envs: {sps:10,.0f} control steps/s  -> {steps / 1e6:.0f}M steps ~ {1.4 * steps / sps / 3600:.1f} h", flush=True)
        best = max(best, (sps, B))
    print(f"BEST_ENVS={best[1]}")


def check():
    """Everything that must hold before paying for a GPU."""
    for spec in ("star-4x2", "snake-12"):
        r = S.make_robot(spec)
        env = S.TrussEnv(r)
        assert len(r.edges) == 3 * r.n - 6
        P = env.P_rest
        R = np.zeros((len(r.edges), 3 * r.n))
        for k, (i, j) in enumerate(r.edges):
            R[k, 3 * i:3 * i + 3], R[k, 3 * j:3 * j + 3] = P[i] - P[j], P[j] - P[i]
        assert np.linalg.matrix_rank(R) == len(r.edges), "a strut is redundant"
        assert env.over.struts(P, np).max() == 0, "rest pose self-intersects"
        print(f"{spec}: {r.n} nodes, {len(r.edges)} independent actuators, stands on nodes "
              f"{np.flatnonzero(P[:, 2] < T_FOOT).tolist()}, height {100 * P[:, 2].max():.0f} cm")
    # feet must hold on a slope below the friction angle and slide above it
    def slide(mu, deg):
        g = 9.81 * jp.array([jp.sin(jp.radians(deg)), 0, -jp.cos(jp.radians(deg))])
        s = env.sys.replace(geom_friction=env.sys.geom_friction.at[:, 0].multiply(mu / 1.2), opt=env.sys.opt.replace(gravity=g))
        d = env.reset_at(jax.random.PRNGKey(0), 0.0).pipeline_state
        e = jax.lax.fori_loop(0, int(1 / S.PHYS_DT), lambda _, x: mjx.step(s, x), d)
        return 100 * (env.unpack(e)[0] - env.unpack(d)[0])[:, 0].mean()
    sink = 1000 * (T_RADIUS - env.P_rest[:, 2].min())
    cm = jax.jit(jax.vmap(slide))(jp.array([1.2, 0.3, 0.3]), jp.array([20.0, 10.0, 25.0]))
    print(f"slope: moved {cm[0]:.1f} cm and {cm[1]:.1f} cm where feet must hold, {cm[2]:.0f} cm where they must slide; feet sink {sink:.1f} mm")
    assert cm[0] < 1 and cm[1] < 1 and cm[2] > 20 and sink < 1, "foot contact is wrong"
    # docking: hang the cube on a raised tip, hold 2 s, then release
    r = S.make_robot("star-4x2")
    env = S.TrussEnv(r, ("carry",))
    st = jax.jit(env.reset)(jax.random.PRNGKey(0))
    tip = env.P_rest[r.tips[3]]
    q = st.pipeline_state.qpos.at[env.nq:env.nq + 7].set(
        jp.array([*(tip - [0, 0, S.OBJ_HALF + 0.009]), 1, 0, 0, 0]))
    step = jax.jit(env.step)
    st = st.replace(pipeline_state=st.pipeline_state.replace(qpos=q))
    act = jp.zeros(env.action_size).at[env.nE:].set(1.0)
    for _ in range(20):
        st = step(st, act)
    held = float(env.unpack(st.pipeline_state)[2][2])
    for _ in range(10):
        st = step(st, -act)
    fell = float(env.unpack(st.pipeline_state)[2][2])
    print(f"dock: cube hangs at {100 * held:.1f} cm, after release {100 * fell:.1f} cm")
    assert held > tip[2] - 0.06 and fell < held - 0.05, "docking model broken"
    import shutil
    import tempfile
    out = tempfile.mkdtemp()
    S.EP_LEN = 40                                                 # short episodes: only tests the plumbing
    kw = dict(steps=5120, envs=64, evals=2, eval_envs=8, batch=64, minibatches=2)
    train("star-4x2", S.TASKS, out=out, **kw)
    a = brax_model.load_params(os.path.join(out, "policy_latest.params"))
    train("snake-12", S.TASKS, out=out, **{**kw, "steps": 0, "evals": 1})   # must resume, and fit another body
    b = brax_model.load_params(os.path.join(out, "policy_latest.params"))
    same = jax.tree.map(lambda x, y: bool(np.allclose(x, y)), a[1], b[1])
    assert all(jax.tree.leaves(same)), "resume did not load the saved weights"
    shutil.rmtree(out)
    print("CHECK OK")


T_FOOT, T_RADIUS = 0.0095, S.T.NODE_R

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--robot", default="star-4x2", help="star-<arms>x<segments> | snake-<nodes>, optional -team<k>")
    ap.add_argument("--tasks", default=",".join(S.TASKS))
    ap.add_argument("--steps", type=int, default=150_000_000)
    ap.add_argument("--envs", type=int, default=2048, help="parallel robots; see --bench")
    ap.add_argument("--bench-envs", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    ap.add_argument("--out", default="runs/star")
    ap.add_argument("--init", help="policy_latest.params of any robot (weights fit every body)")
    ap.add_argument("--max-hours", type=float, help="stop at the next evaluation after this long")
    ap.add_argument("--evals", type=int, default=40)
    a = ap.parse_args()
    if a.check:
        check()
    elif a.bench:
        bench(a.robot, a.bench_envs, a.steps)
    else:
        train(a.robot, tuple(a.tasks.split(",")), a.steps, a.envs, a.out, a.init, a.max_hours, a.evals)
